"""What one lost packet does to a TCP stream. A model, not the kernel.

What it is: a TCP relay on 127.0.0.1. A user-space program sees a stream, not
packets, so it cannot lose one. Instead it works out when the lost piece
would have been sent again, and holds it, and everything behind it, until then.
Left out: congestion control. After a loss, real TCP also sends more slowly.
Why it exists in a voice agent: TCP never skips. One late piece of sound makes
all later sound wait, and that is what callers hear as a freeze.
"""
from __future__ import annotations

import asyncio
import time
from collections import deque

from p17_turntaking import FRAME_MS, LOOPBACK
from p17_turntaking.net.relay import Fate, Weather

LATER_PIECES = 3                        # TCP resends after three later pieces were seen (RFC 5681)
TIMER_MS = 200                          # Linux waits at least this long when nothing follows


# [S9] The lost piece comes back after three more pieces and one round trip, or after the timer.
def recovery_ms(weather: Weather, pieces_follow: bool = True) -> float:
    round_trip = 2 * weather.one_way_ms
    timer = TIMER_MS + round_trip
    return min(LATER_PIECES * FRAME_MS + round_trip, timer) if pieces_follow else timer


class TcpFate:
    """When each piece may be read, given that nothing may overtake."""

    def __init__(self, weather: Weather, seed) -> None:
        self.weather, self.fate, self.free_at = weather, Fate(weather, seed), 0.0
        self.waits = 0

    def release(self, now: float) -> float:
        extra_ms, tries, delay_ms = 0.0, 0, self.fate.next()
        while delay_ms is None:                         # lost: wait for the second copy, which may be lost too
            extra_ms += recovery_ms(self.weather) if tries == 0 else (TIMER_MS + 2 * self.weather.one_way_ms) * 2 ** (tries - 1)
            tries, delay_ms = tries + 1, self.fate.next()
        at = now + (delay_ms + extra_ms) / 1000
        self.waits += at < self.free_at
        self.free_at = max(self.free_at, at)
        return self.free_at


class TcpRelay:
    def __init__(self, weather: Weather, seed: int, target_port: int) -> None:
        self.weather, self.seed, self.target_port = weather, seed, target_port
        self.fates = {name: TcpFate(Weather(), 0) for name in "ab"}
        self.tasks: list[asyncio.Task] = []

    async def open(self) -> "TcpRelay":
        self.server = await asyncio.start_server(self._serve, LOOPBACK, 0)
        self.port = self.server.sockets[0].getsockname()[1]
        return self

    def start_weather(self) -> None:
        self.fates = {name: TcpFate(self.weather, [self.seed, i]) for i, name in enumerate("ab")}

    async def _serve(self, reader, writer) -> None:
        far_reader, far_writer = await asyncio.open_connection(LOOPBACK, self.target_port)
        self.tasks += [asyncio.create_task(self._carry("a", reader, far_writer)), asyncio.create_task(self._carry("b", far_reader, writer))]

    async def _carry(self, name: str, reader, writer) -> None:
        waiting: deque[tuple[float, bytes]] = deque()
        more = asyncio.Event()

        async def deliver():
            while True:
                while waiting:
                    at, data = waiting[0]
                    await asyncio.sleep(max(0.0, at - time.monotonic()))
                    waiting.popleft()
                    writer.write(data)
                more.clear()
                await more.wait()

        task = asyncio.create_task(deliver())
        try:
            while data := await reader.read(65536):     # one message of 20 ms at a time, so one read is one piece
                waiting.append((self.fates[name].release(time.monotonic()), data))
                more.set()
        finally:
            task.cancel()
            writer.close()

    def close(self) -> None:
        for task in self.tasks:
            task.cancel()
        self.server.close()
