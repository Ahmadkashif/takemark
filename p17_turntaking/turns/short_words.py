"""What was that short sound: a hum, or "wait"?

What it is: P16's Whisper again, on a 4 second window, told which short words
to expect. The list has hums and real interruptions, so it leans neither way.
Why it exists in a voice agent: the agent's voice is on hold while this runs,
so it must be quick. Checked on six voices that the measured set does not use: "uh-huh"
is often misheard even so, and then the agent stops.
"""
from __future__ import annotations

import asyncio

import numpy as np

from p16_agent.stt import FRAMES_PER_S
from p17_turntaking import MODEL_RATE_HZ

WINDOW_S = 4
EXPECT = "Mm-hmm. Wait. Uh-huh. Stop. Okay. No. Yeah. Hold on. Right."
MOST_TOKENS = 8                         # it likes to repeat a short word until it runs out


class ShortWords:
    """Borrows the loaded model from a P16 `Whisper`."""

    def __init__(self, whisper) -> None:
        self.whisper = whisper
        self.start = whisper.model.get_prompt(whisper.tokenizer, whisper.tokenizer.encode(" " + EXPECT), without_timestamps=True)

    # [S20] A short window, because Whisper reads every second of it, spoken or not.
    def recognize(self, pcm: bytes) -> str:
        sound = np.frombuffer(pcm, dtype="<i2").astype(np.float32)[-(WINDOW_S - 1) * MODEL_RATE_HZ:] / 32768
        padded = np.pad(sound, (0, WINDOW_S * MODEL_RATE_HZ - len(sound)))
        model = self.whisper.model
        mel = model.feature_extractor(padded)[:, :WINDOW_S * FRAMES_PER_S]
        result = model.model.generate(model.encode(mel), [self.start], beam_size=1, max_length=len(self.start) + MOST_TOKENS, suppress_blank=True)[0]
        return self.whisper.tokenizer.decode(result.sequences_ids[0]).strip()

    async def transcribe(self, pcm: bytes) -> str:
        return await asyncio.get_running_loop().run_in_executor(self.whisper.pool, self.recognize, pcm)
