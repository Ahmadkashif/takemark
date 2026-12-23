"""Two-way sound between two ends, over WebRTC or over a WebSocket.

What it is: end `a` is the caller and end `b` is the agent. Each end has a
queue of sound to send and is told about every 20 ms of sound it hears. The
two transports have the same shape, so everything above them is the same.
Why it exists in a voice agent: to compare transports, nothing else may change.
"""
from __future__ import annotations

import asyncio
import fractions
import time
from collections import deque
from typing import Callable

import numpy as np

from p17_turntaking import FRAME_MS, LOOPBACK, MODEL_RATE_HZ, NET_RATE_HZ
from p17_turntaking.net.jitter import BUFFER_MS, Player
from p17_turntaking.net.relay import Relay, Weather

FRAME = MODEL_RATE_HZ * FRAME_MS // 1000                # 320 samples
SILENCE = bytes(FRAME * 2)
TICK_S = FRAME_MS / 1000
Heard = Callable[[float, bytes, bool], None]            # (time it is heard, 16 kHz frame, was it made up)


class End:
    """One side: what it says, and what happens when it hears something."""

    def __init__(self) -> None:
        self.saying: deque[bytes] = deque()
        self.on_heard: Heard = lambda at, frame, filled: None
        self.on_sent: Callable[[float, bytes], None] = lambda at, frame: None
        self.pull: Callable[[], bytes | None] | None = None         # a live source instead of the queue
        self.worst_ms = 0.0

    def say(self, pcm: bytes) -> None:
        for i in range(0, len(pcm), FRAME * 2):
            self.saying.append(pcm[i:i + FRAME * 2].ljust(FRAME * 2, b"\0"))

    def next_frame(self, at: float) -> bytes | None:
        """None means nothing to say."""
        frame = self.pull() if self.pull else self.saying.popleft() if self.saying else None
        self.on_sent(at, frame or SILENCE)
        return frame


async def ticks(end: End, running: Callable[[], bool]):
    """The end's own sound clock: one step every 20 ms."""
    start, n = time.monotonic(), 0
    while running():
        n += 1
        due = start + n * TICK_S
        await asyncio.sleep(max(0.0, due - time.monotonic()))
        end.worst_ms = max(end.worst_ms, (time.monotonic() - due) * 1000)
        yield due


class QueuePlayer:
    """The simple player most WebSocket clients have: wait for a little sound, then play whatever comes, in order."""

    def __init__(self, end: End, buffer_ms: float) -> None:
        self.end, self.need = end, max(1, round(buffer_ms / FRAME_MS))
        self.waiting: deque[bytes] = deque()
        self.playing = False
        self.dry_frames = 0

    def push(self, frame: bytes) -> None:
        self.waiting.append(frame)

    async def run(self, running) -> None:
        idle = 0
        async for due in ticks(self.end, running):
            idle = 0 if self.waiting else idle + 1
            if not self.playing and (len(self.waiting) >= self.need or (self.waiting and idle > self.need)):
                self.playing = True
            if self.playing and self.waiting:
                self.end.on_heard(due, self.waiting.popleft(), False)
            else:
                if idle * FRAME_MS > 1000:              # a second of nothing: the reply is over, so buffer again next time
                    self.playing = False
                self.end.on_heard(due, SILENCE, True)


class RtcLink:
    """Opus over WebRTC, through the UDP relay."""

    def __init__(self, weather: Weather, seed: int, buffer_ms: float = BUFFER_MS, stock_buffer: bool = False) -> None:
        self.weather, self.seed, self.buffer_ms, self.stock = weather, seed, buffer_ms, stock_buffer
        self.a, self.b, self.running, self.tasks = End(), End(), True, []

    async def open(self) -> "RtcLink":
        from p17_turntaking.net.rtc import join

        self.relay = await Relay(self.weather, self.seed).open()
        self.tracks = {"a": live_track(self.a, lambda: self.running), "b": live_track(self.b, lambda: self.running)}
        self.players = {name: Player(self.buffer_ms, on_frame=self._hearer(end)) for name, end in (("a", self.a), ("b", self.b))}
        self.peers = await join(self.tracks["a"], self.tracks["b"], self.relay, None if self.stock else self.players)
        if self.stock:
            self.queues = {name: QueuePlayer(end, self.buffer_ms) for name, end in (("a", self.a), ("b", self.b))}
            self.tasks = [asyncio.create_task(self._stock(self.peers[name], q)) for name, q in self.queues.items()]
            self.tasks += [asyncio.create_task(q.run(lambda: self.running)) for q in self.queues.values()]
        else:
            self.tasks = [asyncio.create_task(p.run()) for p in self.players.values()]
        return self

    def start(self) -> None:
        self.relay.start_weather()
        for track in self.tracks.values():
            track.go.set()

    @staticmethod
    def _hearer(end: End):
        import soxr

        down = soxr.ResampleStream(NET_RATE_HZ, MODEL_RATE_HZ, 1, dtype="float32", quality="MQ")
        spare = [np.zeros(0, dtype=np.float32)]

        def on_frame(due: float, rtp: int, sound: np.ndarray, filled: bool) -> None:
            spare[0] = np.concatenate([spare[0], down.resample_chunk(sound)])
            while len(spare[0]) >= FRAME:
                part, spare[0] = spare[0][:FRAME], spare[0][FRAME:]
                end.on_heard(due, (np.clip(part, -1, 1) * 32767).astype("<i2").tobytes(), filled)
        return on_frame

    # [S12] The library's own buffer and decoder, played in order.
    async def _stock(self, peer, queue: QueuePlayer) -> None:
        from aiortc.mediastreams import MediaStreamError

        track = peer.getReceivers()[0].track
        end_like = type("Tap", (), {"on_heard": staticmethod(lambda at, frame, filled: queue.push(frame))})()
        hear = self._hearer(end_like)
        try:
            while self.running:
                frame = await track.recv()
                hear(0.0, 0, frame.to_ndarray().reshape(-1, 2)[:, 0].astype(np.float32) / 32768, False)
        except MediaStreamError:
            pass

    async def close(self) -> None:
        self.running = False
        for player in self.players.values():
            player.running = False
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        await asyncio.gather(*(p.close() for p in self.peers.values()))
        self.relay.close()


def live_track(end: End, running):
    """A WebRTC track that sends what the end says, or silence, at the speed of real time."""
    from aiortc.mediastreams import MediaStreamError, MediaStreamTrack
    from av import AudioFrame

    class Live(MediaStreamTrack):
        kind = "audio"

        def __init__(self) -> None:
            super().__init__()
            self.go, self.clock, self.count = asyncio.Event(), None, 0

        async def recv(self):
            await self.go.wait()
            self.clock = self.clock or ticks(end, running)
            try:
                due = await anext(self.clock)
            except StopAsyncIteration:
                raise MediaStreamError from None
            frame = AudioFrame.from_ndarray(np.frombuffer(end.next_frame(due) or SILENCE, dtype="<i2")[None], format="s16", layout="mono")
            frame.pts, frame.sample_rate, frame.time_base = self.count * FRAME, MODEL_RATE_HZ, fractions.Fraction(1, MODEL_RATE_HZ)
            self.count += 1
            return frame
    return Live()


class WsLink:
    """Raw 16 kHz sound over a WebSocket, through the TCP model."""

    def __init__(self, weather: Weather, seed: int, buffer_ms: float = BUFFER_MS) -> None:
        self.weather, self.seed = weather, seed
        self.a, self.b, self.running, self.tasks = End(), End(), True, []
        self.player = QueuePlayer(self.a, buffer_ms)

    async def open(self) -> "WsLink":
        from websockets.asyncio.client import connect
        from websockets.asyncio.server import serve

        from p17_turntaking.net.tcp_delay import TcpRelay

        self.joined, self.go = asyncio.Event(), asyncio.Event()
        plain = {"compression": None, "ping_interval": None}
        self.server = await serve(self._agent, LOOPBACK, 0, **plain)
        self.relay = await TcpRelay(self.weather, self.seed, self.server.sockets[0].getsockname()[1]).open()
        self.client = await connect(f"ws://{LOOPBACK}:{self.relay.port}", proxy=None, **plain)
        await self.joined.wait()
        self.tasks = [asyncio.create_task(c) for c in (self._send(self.client, self.a, always=True), self._listen(), self.player.run(lambda: self.running))]
        return self

    def start(self) -> None:
        self.relay.start_weather()
        self.go.set()

    async def _send(self, socket, end: End, always: bool) -> None:
        """The caller's side always sends, like an open line. The agent's side sends only when it speaks."""
        await self.go.wait()
        async for due in ticks(end, lambda: self.running):
            frame = end.next_frame(due)
            if frame is not None or always:
                await socket.send(frame or SILENCE)

    async def _agent(self, socket) -> None:
        from websockets.exceptions import ConnectionClosed

        self.joined.set()
        sending = asyncio.create_task(self._send(socket, self.b, always=False))
        try:
            async for frame in socket:                  # the agent needs no player: it takes sound as it comes
                self.b.on_heard(time.monotonic(), frame, False)
        except ConnectionClosed:
            pass                                        # the call is over
        finally:
            sending.cancel()

    async def _listen(self) -> None:
        async for frame in self.client:
            self.player.push(frame)

    async def close(self) -> None:
        self.running = False
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        self.relay.close()
        self.client.transport.abort()
        self.server.close()


LINKS = {"WebRTC": RtcLink, "WebSocket": WsLink}
