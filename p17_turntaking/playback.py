"""Play the line back from the mark, and stop when the director speaks.

What it is: P16's agent with a very small job. Asked to play, it plays the
narrator's own recording from the marked word. There is no language model
here: the dialogue has one step and the voice is a recording.
Why it exists in a voice agent: the brief asks that the director's
interruption uses the agent's own barge-in, not a second copy of it.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

import numpy as np

from p17_turntaking import MODEL_RATE_HZ

ASK, HUM, STOP = "Play it from the mark.", "Mm-hmm.", "Wait."
HUM_AFTER_S, STOP_AFTER_S = 1.5, 2.0
PLAY_WORDS = ("play", "mark", "again", "back")
LONGEST_S = 60.0


@dataclass
class Step:
    kind: str
    task: str = ""
    fixed: str = "the narrator's recording"
    urgent: str = ""


class OneJob:
    """The dialogue: whatever is asked, the answer is the recording. The step's name says if that was meant."""

    done = False

    def next(self, text: str) -> Step:
        return Step("replay" if any(w in text.lower() for w in PLAY_WORDS) else "listen")

    def allowed(self, move, piece: str) -> bool:
        return True

    def complete(self, move, said: str) -> bool:
        return True

    def undo(self) -> None:
        pass


class NoBrain:
    first_token_at = 0.0

    async def reply(self, task: str):
        yield "from the mark"


@dataclass
class Tape:
    """The voice: the recording, from the marked word on."""

    pcm: bytes

    async def speak(self, text: str) -> bytes:
        return self.pcm


def from_mark(audio: np.ndarray, position_s: float) -> bytes:
    return (np.clip(audio[max(0, round(position_s * MODEL_RATE_HZ)):], -1, 1) * 32767).astype("<i2").tobytes()


def how_quiet(ms: int) -> str:
    """The reading has pauses of its own. If "wait" falls in one, there was nothing to cut off."""
    return f"quiet {ms} ms after its first sound" if ms > 0 else "in a pause of the reading, so it was quiet already"


# [S32] The director hums, and it goes on. The director says "wait", and P16's own `_barge_in` stops it.
async def play_from_mark(line, stt, tape: bytes, says: dict[str, bytes], tell=lambda kind, data: None) -> dict:
    """`says` holds the director's three lines as 16 kHz sound."""
    from p16_agent.agent import Agent, State
    from p16_agent.ears import TurnEars
    from p17_turntaking.turns.ears import HoldEars
    from p17_turntaking.turns.short_words import ShortWords

    began = time.monotonic()
    log: list[dict] = []

    def note(kind: str, data=None) -> None:
        log.append({"at_s": round(time.monotonic() - began, 2), "what": kind})
        tell(kind, data)

    speaking = asyncio.Event()

    def on_event(kind, data) -> None:
        if kind == "speaking":
            note("playing")
            speaking.set()

    agent = Agent(line, TurnEars(), stt, NoBrain(), Tape(tape), OneJob(), on_event=on_event)
    agent.ears = ears = HoldEars(agent.ears, line, lambda: agent.state is State.SPEAKING and agent.reply is not None, ShortWords(stt).transcribe)
    out: dict = {}

    async def director() -> None:
        await asyncio.sleep(0.5)
        note(f"director: {ASK}")
        line.say(says[ASK])
        await asyncio.wait_for(speaking.wait(), 15)
        await asyncio.sleep(HUM_AFTER_S)
        note(f"director: {HUM}")
        line.say(says[HUM])
        await asyncio.sleep(HUM_AFTER_S + STOP_AFTER_S)
        out["went_on"] = not agent.barge_ins
        note("still playing" if out["went_on"] else "stopped by the hum")
        note(f"director: {STOP}")
        spoke, _ = line.say(says[STOP])
        end = time.monotonic() + 4
        while not agent.barge_ins and time.monotonic() < end:
            await asyncio.sleep(0.02)
        out["stopped"] = out["went_on"] and bool(agent.barge_ins)
        if out["went_on"] and agent.barge_ins:
            out["quiet_after_ms"] = round(1000 * (agent.barge_ins[-1]["last_sound"] - spoke))
            note(f"stopped by \"{STOP}\", {how_quiet(out['quiet_after_ms'])}")
        await asyncio.sleep(0.3)
        line.hang_up()

    task = asyncio.create_task(director())
    try:
        await asyncio.wait_for(agent.run(), LONGEST_S)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    return {**out, "held": ears.log, "log": log}
