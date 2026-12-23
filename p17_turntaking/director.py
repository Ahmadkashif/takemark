"""The scripted director: listens to what came through, and clicks on a word.

What it is: it holds the clean sound of each word on its list. Several times a
second it slides those over the last seconds it *heard* and looks for a match.
When one fits, it clicks a fixed time after the word began. That fixed time is
taken off again, because hand speed is not what we measure.
Why it exists in a voice agent: a test must not read the answer from the clock
it is testing. This director is never told a time, only a sound.
"""
from __future__ import annotations

import asyncio
import time

import numpy as np

from p17_turntaking import MODEL_RATE_HZ, NET_RATE_HZ
from p17_turntaking.marks import SLATE_AT_S, Mark, slate

DOWN = NET_RATE_HZ // MODEL_RATE_HZ
WINDOW_S = 1.6                          # how much of the last sound is searched
LOOK_EVERY_S = 0.2
WORD_S = 0.40                           # how much of the word, from its first sample, must match
MATCH = 0.55                            # normalised correlation, 1 is perfect
SLATE_MATCH = 0.6
HAND_S = 0.70                           # the click comes this long after the word began, and is corrected for


# [S5] Slide the clean word over the heard sound. The best fit says where the word began.
class Heard:
    """The last sound heard, ready to be searched for several words."""

    def __init__(self, sound: np.ndarray, longest: int) -> None:
        self.length, self.size = len(sound), 1 << (len(sound) + longest).bit_length()
        self.spectrum = np.fft.rfft(sound, self.size)
        self.energy = np.concatenate([[0.0], np.cumsum(sound.astype(np.float64) ** 2)])

    def find(self, wanted: np.ndarray) -> tuple[int, float]:
        """(start in samples, normalised correlation) of the best place."""
        n = self.length - len(wanted) + 1
        if n <= 0:
            return 0, 0.0
        product = np.fft.irfft(self.spectrum * np.conj(np.fft.rfft(wanted, self.size)), self.size)[:n]
        energy = self.energy[len(wanted):] - self.energy[:-len(wanted)]
        score = product / np.sqrt(np.maximum(energy, 1e-6) * float((wanted.astype(np.float64) ** 2).sum()))
        best = int(score.argmax())
        return best, float(score[best])


def search(sound: np.ndarray, wanted: dict) -> dict:
    """Runs on a worker thread, so the sound clock never waits for it."""
    from scipy.signal import resample_poly

    heard = Heard(resample_poly(sound, 1, DOWN), int(WORD_S * MODEL_RATE_HZ))
    return {name: heard.find(part) for name, part in wanted.items()}


class Director:
    def __init__(self, player, take: dict, audio: np.ndarray, send, clock=time.time, reaction_ms: float = 0.0) -> None:
        self.player, self.send, self.clock, self.reaction_s = player, send, clock, reaction_ms / 1000
        size = int(WORD_S * MODEL_RATE_HZ)
        self.wanted = {m["id"]: (m["note"], audio[m["sample"]:m["sample"] + size]) for m in take["marks"]}
        self.slates: dict[int, float] = {}
        self.log: dict[str, dict] = {}
        self.best: dict[str, float] = {}            # the closest any sound came to each word

    async def look(self) -> None:
        """One glance back over the last sound: slates first, then words."""
        frames = list(self.player.frames)[-round(WINDOW_S * 50):]
        wanted = {n: slate(n, MODEL_RATE_HZ) for n in range(len(SLATE_AT_S)) if n not in self.slates}
        wanted |= {name: part for name, (_, part) in self.wanted.items()}
        if len(frames) < 10 or not wanted:
            return
        found = await asyncio.to_thread(search, np.concatenate([f[2] for f in frames]), wanted)
        for name, (at, score) in found.items():
            if isinstance(name, int) and score >= SLATE_MATCH:
                frame, inside = divmod(at * DOWN, len(frames[0][2]))
                self.slates[name] = frames[frame][1] + inside - SLATE_AT_S[name] * NET_RATE_HZ
            elif not isinstance(name, int):
                self.best[name] = max(self.best.get(name, 0.0), round(score, 3))
                if score >= MATCH:
                    self._heard(name, frames[0][0] + at / MODEL_RATE_HZ, score)

    def _heard(self, name: str, began_at: float, score: float) -> None:
        note, _ = self.wanted.pop(name)
        wait = began_at + HAND_S + self.reaction_s - time.monotonic()
        self.log[name] = {"match": round(score, 3), "late_hand_ms": round(max(0.0, -wait) * 1000, 2)}
        asyncio.get_running_loop().call_later(max(0.0, wait), self._click, name, note, began_at)

    def zero_rtp(self) -> float:
        """The RTP time of timeline zero: the middle answer of the slates heard."""
        return float(np.median(list(self.slates.values()))) if self.slates else float("nan")

    def _click(self, name: str, note: str, began_at: float) -> None:
        now = time.monotonic()
        mark = Mark(name, note, self.player.rtp_at(now) - HAND_S * NET_RATE_HZ, self.zero_rtp(), self.player.first_rtp, self.clock() - HAND_S)
        self.log[name]["hand_error_ms"] = round((now - began_at - HAND_S) * 1000, 3)
        self.send(mark)

    async def run(self) -> None:
        while True:
            await asyncio.sleep(LOOK_EVERY_S)
            await self.look()
