"""A bad network that you can repeat: our own UDP relay.

What it is: two sockets on 127.0.0.1. Each peer thinks its socket is the other
peer. Every packet that comes in may be lost, held for a while, or let past
later ones, by a seeded random stream. Each direction has its own stream.
Why it exists in a voice agent: loss and delay are where voice products break,
and nobody can debug a fault that never happens twice.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace

import numpy as np

from p17_turntaking import LOOPBACK


@dataclass(frozen=True)
class Weather:
    """What happens to a packet on each one-way trip."""
    loss: float = 0.0                   # share of packets lost
    jitter_ms: float = 0.0              # each packet is up to this much early or late, evenly spread
    rtt_ms: float = 0.0                 # extra round trip; half is added each way
    burst: float = 1.0                  # mean length of a run of losses; 1 means independent
    reorder: float = 0.0                # share of packets that jump the queue

    @property
    def one_way_ms(self) -> float:
        return self.rtt_ms / 2 + self.jitter_ms         # the centre moves up, so nothing arrives before it was sent


CONDITIONS = {
    "clean": Weather(),
    "loss 2%": Weather(loss=0.02),
    "loss 5%": Weather(loss=0.05),
    "jitter 50 ms": Weather(jitter_ms=50),
    "RTT +150 ms": Weather(rtt_ms=150),
    "loss 2%, RTT +150 ms": Weather(loss=0.02, rtt_ms=150),
    "loss 5%, jitter, RTT": Weather(loss=0.05, jitter_ms=50, rtt_ms=150),
}


# [S14] One packet's fate. The same seed gives the same fates in the same order.
class Fate:
    def __init__(self, weather: Weather, seed) -> None:
        self.weather, self.random, self.losing = weather, np.random.default_rng(seed), False
        self.seen = self.lost = 0

    def next(self) -> float | None:
        """Delay in ms, or None when the packet is lost."""
        w = self.weather
        chance, spread, jump = self.random.random(3)        # always three draws, so one setting never shifts another
        stay = 1 - 1 / w.burst
        enter = w.loss * (1 - stay) / (1 - w.loss) if w.loss < 1 else 1.0
        self.losing = bool(chance < (stay if self.losing and w.burst > 1 else enter if w.burst > 1 else w.loss))
        self.seen += 1
        self.lost += self.losing
        if self.losing:
            return None
        return 0.0 if jump < w.reorder else w.one_way_ms + (2 * spread - 1) * w.jitter_ms


class Side(asyncio.DatagramProtocol):
    def __init__(self, relay: "Relay", name: str) -> None:
        self.relay, self.name, self.peer = relay, name, None

    def connection_made(self, transport) -> None:
        self.transport = transport
        self.port = transport.get_extra_info("sockname")[1]

    def datagram_received(self, data: bytes, address) -> None:
        self.peer = self.peer or address
        self.relay.carry(self.name, data)


class Relay:
    """`a` and `b` are the two faces. What enters at one leaves from the other."""

    def __init__(self, weather: Weather, seed) -> None:
        self.weather, self.seed = weather, seed
        self.fates = {name: Fate(replace(weather, loss=0, jitter_ms=0, rtt_ms=0), 0) for name in "ab"}
        self.drop_first_media = 0
        self.carried = 0

    async def open(self) -> "Relay":
        loop = asyncio.get_running_loop()
        self.sides = {}
        for name in "ab":
            _, self.sides[name] = await loop.create_datagram_endpoint(lambda name=name: Side(self, name), local_addr=(LOOPBACK, 0))
        return self

    def start_weather(self) -> None:
        """Called once the peers are connected, so every run meets the same fates from its first sound."""
        self.fates = {name: Fate(self.weather, [self.seed, i]) for i, name in enumerate("ab")}

    def carry(self, entered: str, data: bytes) -> None:
        out = self.sides["b" if entered == "a" else "a"]
        if self.drop_first_media and is_media(data):
            self.drop_first_media -= 1
            return
        delay_ms = self.fates[entered].next()
        if delay_ms is None or out.peer is None:
            return
        self.carried += 1
        if delay_ms <= 0:
            out.transport.sendto(data, out.peer)
        else:
            asyncio.get_running_loop().call_later(delay_ms / 1000, self._send, out, data)

    @staticmethod
    def _send(out: Side, data: bytes) -> None:
        if not out.transport.is_closing():
            out.transport.sendto(data, out.peer)

    def close(self) -> None:
        for side in self.sides.values():
            side.transport.close()


def is_media(data: bytes) -> bool:
    """RTP on a shared WebRTC port starts with 128 to 191; its payload type is not an RTCP one (RFC 7983, RFC 5761)."""
    return len(data) > 12 and 128 <= data[0] <= 191 and not 192 <= data[1] <= 223
