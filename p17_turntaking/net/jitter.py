"""The jitter buffer and the player: packets come unevenly, sound must not.

What it is: packets wait in a small buffer, sorted by RTP time. Every 20 ms the
player takes the frame whose time has come. A missing frame is filled with a
fading copy of the last sound, and the clock moves on.
Why it exists in a voice agent: the buffer is a trade. Deep means late, shallow
means gaps. The player also answers this project's main question: which
moment of the recording is in the listener's ear right now?
"""
from __future__ import annotations

import asyncio
import time
from collections import deque

import numpy as np

from p17_turntaking import FRAME_MS, NET_FRAME, NET_RATE_HZ

BUFFER_MS = 100
FADE = 0.6                              # each further missing frame is this much quieter
WRAP = 1 << 32
LATE_TICK_MS = 5.0


def unwrap(timestamp: int, near: int) -> int:
    """RTP time is 32 bits and wraps after a day. Pick the value closest to one we know."""
    return near + ((timestamp - near + WRAP // 2) % WRAP) - WRAP // 2


class OpusEars:
    """Opus packets to 48 kHz mono sound."""

    def __init__(self) -> None:
        from av import CodecContext

        self.codec = CodecContext.create("libopus", "r")
        self.codec.format, self.codec.layout, self.codec.sample_rate = "s16", "stereo", NET_RATE_HZ

    def decode(self, payload: bytes) -> np.ndarray:
        from av.packet import Packet

        frames = self.codec.decode(Packet(payload))
        if not frames:
            return np.zeros(NET_FRAME, dtype=np.float32)
        return np.concatenate([f.to_ndarray().reshape(-1, 2) for f in frames])[:, 0].astype(np.float32) / 32768


class Player:
    """Our own jitter buffer and sound clock. `heard` is what reached the listener's ear."""

    def __init__(self, buffer_ms: float = BUFFER_MS, skip_lost: bool = False, on_frame=None) -> None:
        self.buffer_ms, self.skip_lost, self.on_frame = buffer_ms, skip_lost, on_frame
        self.waiting: dict[int, bytes] = {}
        self.ears = OpusEars()
        self.next_rtp: int | None = None
        self.first_rtp: int | None = None               # of the first packet that arrived
        self.last_sound, self.missing_run = np.zeros(NET_FRAME, dtype=np.float32), 0
        self.frames: deque[tuple[float, int, np.ndarray]] = deque(maxlen=250)      # (play time, RTP time, sound): the last 5 s
        self.counts = {"played": 0, "filled": 0, "late": 0, "late_ticks": 0}
        self.worst_tick_ms = 0.0
        self.started = asyncio.Event()
        self.running = True

    def push(self, timestamp: int, payload: bytes) -> None:
        if not payload:
            return
        if self.first_rtp is None:
            self.first_rtp = self.next_rtp = timestamp
            self.first_at = time.monotonic()
            self.started.set()
        at = unwrap(timestamp, self.next_rtp)
        if at < self.next_rtp and self.counts["played"]:
            self.counts["late"] += 1
            return
        self.next_rtp = min(self.next_rtp, at)          # an older packet that came second, before the sound began
        self.waiting[at] = payload

    # [S11] One frame of sound every 20 ms, whether or not its packet came.
    def _take(self) -> tuple[int, np.ndarray]:
        if self.skip_lost and self.next_rtp not in self.waiting and self.waiting:
            self.next_rtp = min(self.waiting)           # the fault: jump over the hole, so later words come early
        rtp, payload = self.next_rtp, self.waiting.pop(self.next_rtp, None)
        self.next_rtp += NET_FRAME
        self.counts["played"] += 1
        if payload is not None:
            self.last_sound, self.missing_run = self.ears.decode(payload), 0
            return rtp, self.last_sound
        self.counts["filled"] += 1
        self.missing_run += 1
        return rtp, self.last_sound * FADE ** self.missing_run

    async def run(self) -> None:
        await self.started.wait()
        start, tick = self.first_at + self.buffer_ms / 1000, 0
        while self.running:
            due = start + tick * FRAME_MS / 1000
            await asyncio.sleep(max(0.0, due - time.monotonic()))
            late_ms = (time.monotonic() - due) * 1000
            self.counts["late_ticks"] += int(late_ms > LATE_TICK_MS)
            self.worst_tick_ms = max(self.worst_tick_ms, late_ms)
            rtp, sound = self._take()
            self.frames.append((due, rtp, sound))
            if self.on_frame:
                self.on_frame(due, rtp, sound, self.missing_run > 0)
            tick += 1

    # [S5] What is in the ear at this moment, in RTP time.
    def rtp_at(self, when: float) -> float:
        for due, rtp, _ in reversed(self.frames):
            if due <= when:
                return rtp + min((when - due) * NET_RATE_HZ, NET_FRAME)
        raise LookupError("nothing was playing then")
