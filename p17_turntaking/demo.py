"""`demo`: two tabs, one story. A mark lands on its word, on a clean line and on a bad one.

What it is: a real WebRTC call between two Python peers on this computer.
The scripted director marks two words, you can mark more, and then the line
plays back from the mark until the director says "wait".
Why it exists in a voice agent: a number in a table is easy to doubt. This
shows the same code marking the same words in front of you.
"""
from __future__ import annotations

import asyncio
import time
import webbrowser

import numpy as np

from p17_turntaking import LOOPBACK, MODEL_RATE_HZ, NET_RATE_HZ, OUTPUT_DIR
from p17_turntaking.director import HAND_S, Director
from p17_turntaking.marks import REPEAT_GAP_MS, REPEATS, TAKE_AT_S, Inbox, Mark, pack, positions
from p17_turntaking.net.jitter import Player, unwrap
from p17_turntaking.net.links import RtcLink
from p17_turntaking.net.relay import CONDITIONS, Relay
from p17_turntaking.playback import ASK, HUM, STOP, from_mark, how_quiet, play_from_mark
from p17_turntaking.run_marks import timeline, warm_up
from p17_turntaking.script import load, take_audio
from p17_turntaking.web.server import Tabs

SCENES = ("clean", "loss 5%, jitter, RTT")
PEAK_STEP_S = 0.02
SCRIPTED_MARKS = 2                      # the rest of the time is yours
DEMO_VOICE = "af_heart"


def word_at(take: dict, s: float) -> int:
    """The word being spoken at a moment, or the last one before it."""
    return max((i for i, w in enumerate(take["words"]) if w["start_s"] <= s + 0.02), default=0)


def describe(take: dict, places: dict[str, float], by: str) -> dict:
    """Where each stamp put the mark. The audio-time word is taken as the one that was meant, unless the script says."""
    at_s = {k: round(v - TAKE_AT_S, 3) for k, v in places.items()}
    index = word_at(take, at_s["audio time"])
    word = take["words"][index]
    return {"by": by, "word": word["text"], "index": index, "start_s": word["start_s"], "at_s": at_s, "error_ms": {k: round(1000 * (v - word["start_s"])) for k, v in at_s.items()},
            "landed": {k: take["words"][word_at(take, v)]["text"] for k, v in at_s.items()}}


# [S33] The scripted director and your own click use the same path: a sound's RTP time, sent as a mark.
async def scene(tabs: Tabs, take: dict, audio: np.ndarray, name: str) -> list[dict]:
    from p17_turntaking.net.rtc import Pair

    tabs.tell("scene", title="The narrator reads. Marks land as flags on the words.", net=name)
    size = round(PEAK_STEP_S * MODEL_RATE_HZ)
    peaks = np.abs(audio[:len(audio) // size * size]).reshape(-1, size).max(1)
    tabs.tell("take", words=[{"text": w["text"], "start_s": w["start_s"]} for w in take["words"]], step_s=PEAK_STEP_S, peaks=[round(float(p), 3) for p in peaks / peaks.max()])
    landed, inbox, loop = [], Inbox(), asyncio.get_running_loop()
    relay = await Relay(CONDITIONS[name], 1).open()

    def heard(due: float, rtp: int, sound: np.ndarray, filled: bool) -> None:
        tabs.sound(rtp, NET_RATE_HZ, sound, filled)
        if director.slates and rtp // 960 % 5 == 0:
            tabs.tell("heard", s=round((unwrap(rtp, round(director.zero_rtp())) - director.zero_rtp()) / NET_RATE_HZ - TAKE_AT_S, 2))

    def arrived(text: str) -> None:
        now = time.monotonic()
        if inbox.receive(text, now):
            mark = inbox.marks[list(inbox.marks)[-1]][0]
            hand_s = 0.0 if mark.id.startswith("you") else HAND_S
            row = describe(take, positions(mark, now - hand_s, pair.microphone.started_mono) | {"wall clock": mark.wall_s - pair.microphone.started_wall}, "you" if not hand_s else "script")
            landed.append(row)
            tabs.tell("mark", **row)
            print(f"  {name:<22}{row['by']:<8}\"{row['word'].lower()}\"" + "".join(f"  {k} {v:+d} ms" for k, v in row["error_ms"].items()), flush=True)

    player = Player(on_frame=heard)
    pair = Pair(timeline(audio), relay, player, arrived)

    def send(mark: Mark) -> None:
        for n in range(REPEATS):
            loop.call_later(n * REPEAT_GAP_MS / 1000, pair.channel.send, pack(mark))

    def clicked(rtp: float) -> None:
        if director.slates:
            send(Mark(f"you-{len(inbox.marks)}-{time.monotonic():.3f}", "", unwrap(round(rtp), round(director.zero_rtp())), director.zero_rtp(), player.first_rtp, time.time()))

    director = Director(player, {**take, "marks": take["marks"][:SCRIPTED_MARKS]}, audio, send)
    await asyncio.to_thread(warm_up)
    await pair.connect()
    tabs.on_click = clicked
    relay.start_weather()
    tasks = [asyncio.create_task(player.run()), asyncio.create_task(director.run())]
    pair.microphone.go.set()
    end = time.monotonic() + len(pair.microphone.sound) / NET_RATE_HZ + 0.5
    while time.monotonic() < end:
        await asyncio.sleep(0.05)
        tabs.tell("at", s=round(pair.microphone.frame * 0.02 - TAKE_AT_S, 2))
    tabs.on_click = lambda rtp: None
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    await pair.close()
    tabs.tell("done")
    return landed


async def replay(tabs: Tabs, take: dict, audio: np.ndarray, mark: dict, stt) -> dict:
    from p17_turntaking.line import NetLine
    from p17_turntaking.run_turns import spoken

    tabs.tell("scene", title="The line plays back from the mark. The director hums, then says wait.", net="clean")
    link = await RtcLink(CONDITIONS["clean"], 1).open()
    line = NetLine(link)
    hears = link.a.on_heard

    def hear(at: float, frame: bytes, filled: bool) -> None:
        hears(at, frame, filled)
        tabs.sound(0, MODEL_RATE_HZ, np.frombuffer(frame, dtype="<i2") / 32768, filled)
    link.a.on_heard = hear
    says = {text: (spoken(text, DEMO_VOICE) * 32767).astype("<i2").tobytes() for text in (ASK, HUM, STOP)}
    began = time.monotonic()

    def tell(kind: str, data) -> None:
        text = f"{time.monotonic() - began:5.1f} s  {kind}"
        tabs.tell("log", text=text)
        print("  " + text, flush=True)
    try:
        return await play_from_mark(line, stt, from_mark(audio, mark["at_s"]["audio time"]), says, tell)
    finally:
        await link.close()


def why_stopped(held: list[dict]) -> str:
    """The first thing that stopped it. If Whisper is too slow on a busy computer, stopping is the safe choice."""
    why = next((h["why"] for h in held if h["what"] == "stopped"), "no reason was logged")
    return {"no verdict in time": "Whisper was too slow, so it stopped to be safe", "long": "it was too long for a hum"}.get(why, f"heard as '{why}'")


async def story(args) -> None:
    from p16_agent.stt import Whisper

    tabs, takes = Tabs(), load("dev")[1]
    take = next(t for t in takes if t["id"] == args.take)
    audio = take_audio(tuple(take["files"]))
    stt = Whisper(threads=args.threads, hint=False, window_s=10)
    stt.recognize(bytes(MODEL_RATE_HZ * 2))
    server = None
    if not args.no_browser:
        server = await tabs.serve(args.port)
        pages = [f"http://{LOOPBACK}:{args.port}/{page}" for page in ("narrator", "director")]
        print("open these two tabs, then press Begin in the director's: " + "  ".join(pages), flush=True)
        for page in pages:
            webbrowser.open(page)
        await tabs.begin.wait()
    rows = []
    for name in args.condition:
        rows += await scene(tabs, take, audio, name)
    if rows:
        out = await replay(tabs, take, audio, rows[0], stt)
        line = f"the hum {'did not stop it' if out['went_on'] else 'stopped it (' + why_stopped(out['held']) + ')'}; \"{STOP}\" " + ("stopped it, " + how_quiet(out['quiet_after_ms']) if out["stopped"] else "did not get its turn")
        tabs.tell("log", text=line)
        print("  " + line)
    table = OUTPUT_DIR / "marks_test.txt"
    if table.exists():
        text = "\n".join(line for line in table.read_text().splitlines() if "first try" in line or line.startswith("condition"))
        tabs.tell("log", text="\nThe measured table, 252 calls, first tries, audio time:\n" + text)
        print("\nThe measured table, 252 calls, first tries, audio time:\n" + text)
    if server:
        await asyncio.sleep(args.stay_s)
        server.close()
    stt.close()


def run_demo(args) -> None:
    asyncio.run(story(args))
