"""Ears that ask "is it finished?" in each pause, in place of a fixed wait.

What it is: P16's ears, with a judge. 200 ms into a pause the judge hears the
last 8 seconds. A yes ends the turn at once. A no waits for a longer timer.
Why it exists in a voice agent: a fixed timer makes everyone wait as long as
the slowest thinker. A judge can be quick with some and patient with others.
"""
from __future__ import annotations

import time
from typing import Callable

import numpy as np

from p16_agent import FRAME_MS
from p16_agent.ears import PAUSE_MS, TurnEars
from p16_agent.stages import SpeechEvent
from p17_turntaking.eot.data import LAST_S

FALLBACK_MS = 1200                      # picked from the real pauses (`eot anchor`), before the 30 sentences were made
KEEP_BYTES = round(LAST_S * 16000) * 2


class MindEars(TurnEars):
    """`judge` takes float sound at 16 kHz and gives a number; above 0 means finished."""

    def __init__(self, judge: Callable[[np.ndarray], float], fallback_ms: int = FALLBACK_MS, detector: str = "silero") -> None:
        super().__init__(detector, stop_ms=fallback_ms, pause_ms=PAUSE_MS)
        self.judge, self.sound, self.asked = judge, bytearray(), []

    # [S29] The judge is asked once in each pause. The timer is still there if it says no.
    def push(self, frame: bytes) -> list[SpeechEvent]:
        self.sound += frame
        del self.sound[:-KEEP_BYTES]
        out = super().push(frame)
        if self.open and any(e.kind == "pause" for e in out):
            begin = time.perf_counter()
            score = self.judge(np.frombuffer(bytes(self.sound), dtype="<i2").astype(np.float32) / 32768)
            self.asked.append({"at_s": round(self.now_s, 3), "score": round(score, 2), "ms": round(1000 * (time.perf_counter() - begin), 1)})
            if score > 0:
                self.open = False
                out.append(SpeechEvent("end", self.last_speech_s, self.now_s))
        return out


def onnx_judge(path, threads: int = 1) -> Callable[[np.ndarray], float]:
    """Our int8 file gives a logit. Smart Turn gives a probability, so it is turned into one."""
    from p17_turntaking.eot.audio_model import mel
    from p17_turntaking.eot.evaluate import SMART_TURN
    from p17_turntaking.eot.export import INPUT, session

    run, probability = session(path, threads), path == SMART_TURN

    def judge(sound: np.ndarray) -> float:
        value = float(run.run(None, {INPUT: mel([sound]).numpy()})[0].reshape(-1)[0])
        return value - 0.5 if probability else value
    return judge


def make_ears(arm: str, name: str = "main", fallback_ms: int = FALLBACK_MS):
    """vad800, vad300, smartturn or ours."""
    from p17_turntaking.eot.evaluate import SMART_TURN
    from p17_turntaking.eot.export import file_of

    if arm.startswith("vad"):
        return TurnEars(stop_ms=int(arm[3:]))
    return MindEars(onnx_judge(SMART_TURN if arm == "smartturn" else file_of(name, "int8")), fallback_ms)
