"""A network where P16's agent expects a phone line.

What it is: `NetLine` has the same methods as P16's `SimLine`, but the
caller's sound and the agent's sound cross WebRTC or a WebSocket.
Why it exists in a voice agent: the agent should not know how the sound
travels. Then a change of transport is one object, and the comparison is fair.
"""
from __future__ import annotations

import asyncio
import time

import numpy as np

from p16_agent.line import INPUT_QUEUE_FRAMES, SPEAKER_AHEAD_FRAMES, SimLine, Playback
from p16_agent.voice import first_sound, last_sound
from p17_turntaking import FRAME_MS, MODEL_RATE_HZ
from p17_turntaking.net.links import SILENCE
from p17_turntaking.turns.ears import Holdable

TICK_S = FRAME_MS / 1000


class HoldLine(Holdable, SimLine):
    """P16's simulated line, able to hold."""


# [S18] One object between the agent and the network.
class NetLine(Holdable, Playback):
    def __init__(self, link, ahead_frames: int | None = SPEAKER_AHEAD_FRAMES) -> None:
        super().__init__(ahead_frames)
        self.link, self.arrived = link, asyncio.Queue(INPUT_QUEUE_FRAMES)
        self.started, self.lost, self.received = 0.0, 0, 0
        self.asked_until = 0.0                          # when the caller's last sample was recorded
        self.ear_sounds: list[float] = []               # when each frame with sound was heard by the caller
        self.closed = asyncio.Event()
        link.b.on_heard, link.b.pull = self._arrive, self._next
        link.a.on_heard, link.a.on_sent = self._caller_hears, self._caller_sent
        self.sent_at = 0.0

    def clock(self, stream_s: float) -> float:
        return self.started + stream_s

    def _arrive(self, at: float, frame: bytes, filled: bool) -> None:
        if not self.received:
            self.started = at - TICK_S
        self.received += 1
        try:
            self.arrived.put_nowait(frame)
        except asyncio.QueueFull:
            self.lost += 1

    def _next(self) -> bytes | None:
        speaking = bool(self.waiting) and not self.held
        frame = self.take(time.monotonic())
        return frame if speaking else None

    def _caller_sent(self, at: float, frame: bytes) -> None:
        self.sent_at = at

    def _caller_hears(self, at: float, frame: bytes, filled: bool) -> None:
        audio = np.frombuffer(frame, dtype="<i2") / 32768
        start = first_sound(audio)
        if frame != SILENCE and start < len(audio):
            self.ear_sounds.append(at + start / MODEL_RATE_HZ)

    def say(self, pcm: bytes) -> tuple[float, float]:
        """The caller speaks now. Returns when the first and last audible samples are recorded."""
        audio = np.frombuffer(pcm, dtype="<i2") / 32768
        begin = (self.sent_at or time.monotonic()) + len(self.link.a.saying) * TICK_S
        self.link.a.say(pcm)
        self.asked_until = begin + last_sound(audio) / MODEL_RATE_HZ
        return begin + first_sound(audio) / MODEL_RATE_HZ, self.asked_until

    def heard_after(self, at: float) -> float | None:
        """The first sound in the caller's ear after a moment."""
        return next((t for t in self.ear_sounds if t > at), None)

    async def run(self) -> None:
        self.link.start()
        await self.closed.wait()

    async def frames(self):
        while (frame := await self.arrived.get()) is not None:
            yield frame

    def hang_up(self) -> None:
        self.closed.set()
        while self.arrived.full():
            self.arrived.get_nowait()
        self.arrived.put_nowait(None)
