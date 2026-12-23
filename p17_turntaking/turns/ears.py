"""Hold first, decide next: "mm-hmm" should not stop the agent, "wait" should.

What it is: ears for P16's agent. When someone speaks over the agent, the
sound is held at once, but the agent is not told yet. If the speech goes on
past 0.9 s it is an interruption. If it ends sooner, the words decide.
Why it exists in a voice agent: people hum and say "okay" while they listen.
An agent that stops each time never finishes a sentence. The price is a short
gap in the agent's voice, and that gap is measured.
"""
from __future__ import annotations

import asyncio
import re
from typing import Awaitable, Callable

from p16_agent import FRAME_MS
from p16_agent.ears import PAUSE_MS, TurnEars
from p16_agent.stages import SpeechEvent

LONG_SPEECH_S = 0.9                     # a hum can last 0.7 s. The first setting, 0.6, stopped the agent for one
KEEP_FRAMES = 15                        # 300 ms from before the detector fired
DECIDE_LIMIT_S = 1.5                    # with no verdict by then, let the caller have the floor
LISTENING_WORDS = {"mm", "mmm", "hmm", "hm", "mhm", "mhmm", "uh", "huh", "uhhuh", "um", "ah", "oh", "okay", "ok", "yeah", "yep", "yes", "right", "write", "sure", "alright"}
FLOOR_WORDS = {"wait", "stop", "no", "hold", "sorry", "cut", "again", "but", "what"}
HUMMED = re.compile(r"m[\W_]*p?h", re.I)        # Whisper has no good spelling for a hum: "mmmhum", "Mamham", "memhums"


# [S20] Only listening words, or no words at all, let the agent go on.
def is_backchannel(text: str) -> bool:
    words = re.findall(r"[a-z]+", re.sub(r"\[.*?\]|\(.*?\)|\*.*?\*", " ", text.lower()).replace("'", ""))
    if HUMMED.search(text) and not FLOOR_WORDS & set(words):
        return True
    return all(word in LISTENING_WORDS for word in words)


class HoldEars:
    """Wraps P16's TurnEars. `talking` says whether the agent is speaking an answer, `line` can hold and go on."""

    def __init__(self, inner: TurnEars, line, talking: Callable[[], bool], transcribe: Callable[[bytes], Awaitable[str]], long_s: float = LONG_SPEECH_S) -> None:
        self.inner, self.line, self.talking, self.transcribe, self.long_s = inner, line, talking, transcribe, long_s
        self.start: SpeechEvent | None = None           # the held start of speech, not yet passed on
        self.late: list[SpeechEvent] = []               # what came after it, also held back
        self.verdict: asyncio.Task | None = None
        self.sound: list[bytes] = []
        self.now_s = 0.0
        self.log: list[dict] = []

    # [S19] Hold the sound, then find out what it was.
    def push(self, frame: bytes) -> list[SpeechEvent]:
        self.now_s += FRAME_MS / 1000
        self.sound.append(frame)
        out: list[SpeechEvent] = []
        for event in self.inner.push(frame):
            if self.start is None and event.kind == "start" and self.talking():
                self.start = event
                self.line.hold()
            elif self.start is None:
                out.append(event)
            elif event.kind == "start":                 # they spoke again before we had decided
                self.late.append(event)
                out += self._interrupted("spoke again")
            else:
                self.late.append(event)
                if event.kind == "pause" and self.verdict is None:
                    self.verdict = asyncio.get_running_loop().create_task(self.transcribe(b"".join(self.sound)))
        if self.start is not None:
            out += self._decide()
        else:
            del self.sound[:-KEEP_FRAMES]
        return out

    def _decide(self) -> list[SpeechEvent]:
        if self.verdict is None:
            # a pause is only sure PAUSE_MS after the speech ended, so that much is not speech
            return self._interrupted("long") if self.now_s - self.start.at_s > self.long_s + PAUSE_MS / 1000 else []
        if self.verdict.done():
            text = self.verdict.result()
            return self._go_on(text) if is_backchannel(text) else self._interrupted(text)
        return self._interrupted("no verdict in time") if self.now_s - self.late[0].sure_s > DECIDE_LIMIT_S else []

    def _go_on(self, text: str) -> list[SpeechEvent]:
        self._note("went on", text)
        self.line.resume()
        self._clear()
        return []

    def _interrupted(self, why: str) -> list[SpeechEvent]:
        self._note("stopped", why)
        # the agent keeps sound by counting back from `sure_s`, so the start is passed on as noticed now
        events = [SpeechEvent("start", self.start.at_s, self.now_s), *self.late]
        self._clear()
        self.line.release()                             # P16 flushes the queue next, so nothing old is heard
        return events

    def _note(self, what: str, why: str) -> None:
        self.log.append({"what": what, "why": why, "from_s": round(self.start.at_s, 3), "held_ms": round((self.now_s - self.start.sure_s) * 1000)})

    def _clear(self) -> None:
        if self.verdict and not self.verdict.done():
            self.verdict.cancel()
        self.start, self.late, self.verdict = None, [], None
        del self.sound[:-KEEP_FRAMES]


class Holdable:
    """Mix in before a P16 line: while held, it plays silence and keeps its place."""

    held = False

    def hold(self) -> None:
        self.held = True

    def resume(self) -> None:
        self.held = False

    release = resume

    def take(self, at: float) -> bytes:
        return bytes(FRAME_MS * 32) if self.held else super().take(at)
