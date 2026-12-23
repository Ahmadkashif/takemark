"""Two WebRTC peers with the relay between them.

What it is: the narrator's peer sends Opus sound and receives marks. The
director's peer receives the sound and sends marks on a data channel. Each is
told that the other lives at the relay's port.
Why it exists in a voice agent: this is the transport real voice products use
in a browser. Lost sound is not sent again, so the talk never stops to wait.
"""
from __future__ import annotations

import asyncio
import fractions
import re
import time

import numpy as np
from aiortc.mediastreams import MediaStreamError, MediaStreamTrack

from p17_turntaking import FRAME_MS, LOOPBACK, NET_FRAME, NET_RATE_HZ
from p17_turntaking.net.jitter import Player
from p17_turntaking.net.loopback import peer_connection
from p17_turntaking.net.relay import Relay

CANDIDATE = re.compile(r"(a=candidate:\S+ \d+ \S+ \d+ )(\S+) (\d+)( typ host)")
CONNECT_LIMIT_S = 30


class Microphone(MediaStreamTrack):
    """Not a microphone: an array, sent at the speed of real time. It waits for `go`."""
    kind = "audio"

    def __init__(self, sound: np.ndarray) -> None:
        super().__init__()
        self.sound = (np.clip(sound, -1, 1) * 32767).astype("<i2")
        self.go, self.frame, self.latest_ms = asyncio.Event(), 0, 0.0
        self.started_mono = self.started_wall = 0.0

    async def recv(self):
        from av import AudioFrame

        await self.go.wait()
        if not self.frame:
            self.started_mono, self.started_wall = time.monotonic(), time.time()
        due = self.started_mono + (self.frame + 1) * FRAME_MS / 1000        # a frame exists once its last sample was recorded
        await asyncio.sleep(max(0.0, due - time.monotonic()))
        self.latest_ms = max(self.latest_ms, (time.monotonic() - due) * 1000)
        at = self.frame * NET_FRAME
        if at >= len(self.sound):
            self.stop()
            raise MediaStreamError
        part = self.sound[at:at + NET_FRAME]
        frame = AudioFrame.from_ndarray(np.pad(part, (0, NET_FRAME - len(part)))[None], format="s16", layout="mono")
        frame.pts, frame.sample_rate, frame.time_base = at, NET_RATE_HZ, fractions.Fraction(1, NET_RATE_HZ)
        self.frame += 1
        return frame


# [S11] aiortc's own buffer holds everything back after one lost packet. This stands in its place.
class Tap:
    """Hands every RTP packet to our player and gives the library nothing to decode."""

    def __init__(self, player: Player) -> None:
        self.player = player

    def add(self, packet, retransmitted: bool = False):
        self.player.push(packet.timestamp, packet._data)
        return False, []


def install_tap(receiver, player: Player) -> None:
    """The one place that touches a private name. A test fails if a new version moves it."""
    name = "_RTCRtpReceiver__jitter_buffer"
    if not hasattr(receiver, name):
        raise RuntimeError("this aiortc keeps its jitter buffer elsewhere; 1.18.0 is pinned")
    setattr(receiver, name, Tap(player))


def through(sdp: str, port: int) -> str:
    """The same description, with every address replaced by the relay's."""
    return CANDIDATE.sub(lambda m: f"{m[1]}{LOOPBACK} {port}{m[4]}", sdp)


class Pair:
    """Narrator, relay, director."""

    def __init__(self, sound: np.ndarray, relay: Relay, player: Player, on_mark, reliable: bool = False) -> None:
        self.relay, self.player = relay, player
        self.microphone = Microphone(sound)
        self.narrator, self.director = peer_connection(), peer_connection()
        self.narrator.addTrack(self.microphone)
        # [S15] Marks travel beside the sound: unordered, and never sent again by the network itself.
        self.channel = self.director.createDataChannel("marks", **({} if reliable else {"ordered": False, "maxRetransmits": 0}))
        self.narrator.on("datachannel", lambda c: c.on("message", on_mark))

    # [S13] Offer and answer, each with the relay's address in it.
    async def connect(self) -> None:
        from aiortc import RTCSessionDescription

        opened = asyncio.Event()
        self.channel.on("open", opened.set)
        self.director.addTransceiver("audio", direction="recvonly")
        await self.director.setLocalDescription(await self.director.createOffer())
        offer = self.director.localDescription
        await self.narrator.setRemoteDescription(RTCSessionDescription(through(offer.sdp, self.relay.sides["a"].port), offer.type))
        await self.narrator.setLocalDescription(await self.narrator.createAnswer())
        answer = self.narrator.localDescription
        self.relay.sides["a"].peer = self._address(answer.sdp)
        self.relay.sides["b"].peer = self._address(offer.sdp)
        await self.director.setRemoteDescription(RTCSessionDescription(through(answer.sdp, self.relay.sides["b"].port), answer.type))
        for transceiver in self.director.getTransceivers():
            install_tap(transceiver.receiver, self.player)
        await asyncio.wait_for(opened.wait(), CONNECT_LIMIT_S)

    @staticmethod
    def _address(sdp: str) -> tuple[str, int]:
        found = CANDIDATE.search(sdp)
        if found is None or found[2] != LOOPBACK:
            raise RuntimeError("a peer offered an address outside this machine")
        return found[2], int(found[3])

    async def close(self) -> None:
        self.player.running = False
        await asyncio.gather(self.narrator.close(), self.director.close())
        self.relay.close()
