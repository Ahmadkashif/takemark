"""Is the speaker finished? Asked of the sound alone.

What it is: Whisper-tiny's encoder on the last 8 seconds, then a small head
that weighs the moments and gives one number. The first two layers stay as
OpenAI trained them, and their output is saved, so training is cheap on a CPU.
Why it exists in a voice agent: a voice falls when a sentence ends and hangs
when it goes on. A silence timer hears neither.
"""
from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

from p17_turntaking import MODEL_RATE_HZ, SEED, STORE_DIR
from p17_turntaking.eot.data import LAST_S, Clips

WHISPER_DIR = STORE_DIR / "whisper-tiny"
WEIGHT_DIR = STORE_DIR / "weights"
MEL_FRAMES, STATES, WIDTH = 800, 400, 384           # 8 s of sound
FROZEN_LAYERS = 2
HELD_BACK = 0.1                                     # share of the training clips kept for choosing settings


def is_held_back(fact: dict) -> bool:
    """By a hash of the recording's name, so the choice never moves."""
    return int(hashlib.sha256(fact["group"].encode()).hexdigest()[:8], 16) / 2 ** 32 < HELD_BACK


@lru_cache(maxsize=1)
def extractor():
    from transformers import WhisperFeatureExtractor

    return WhisperFeatureExtractor(chunk_length=int(LAST_S))


# [S23] Right-aligned: the end of the sound is always in the same place, and the past is padded.
def mel(clips: list[np.ndarray]) -> torch.Tensor:
    n = round(LAST_S * MODEL_RATE_HZ)
    padded = [np.pad(x[-n:], (n - len(x[-n:]), 0)) for x in clips]
    return extractor()(padded, sampling_rate=MODEL_RATE_HZ, return_tensors="pt", padding="max_length", max_length=n, truncation=True, do_normalize=True).input_features


class LowLayers(nn.Module):
    """The part that is never trained."""

    def __init__(self, encoder) -> None:
        super().__init__()
        self.conv1, self.conv2, self.layers = encoder.conv1, encoder.conv2, encoder.layers[:FROZEN_LAYERS]
        self.register_buffer("places", encoder.embed_positions.weight[:STATES].detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = nn.functional.gelu(self.conv2(nn.functional.gelu(self.conv1(x)))).permute(0, 2, 1) + self.places
        for layer in self.layers:
            x = layer(x, None)
        return x


class Head(nn.Module):
    """The part that is trained: two layers, a weight for each moment, one number."""

    def __init__(self, encoder) -> None:
        super().__init__()
        self.layers, self.norm = encoder.layers[FROZEN_LAYERS:], encoder.layer_norm
        self.weigh = nn.Sequential(nn.Linear(WIDTH, 64), nn.Tanh(), nn.Linear(64, 1))
        self.judge = nn.Sequential(nn.Linear(WIDTH, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, None)
        x = self.norm(x)
        return self.judge((torch.softmax(self.weigh(x), dim=1) * x).sum(1)).squeeze(-1)


class AudioModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        from transformers import WhisperModel

        torch.manual_seed(SEED)
        encoder = WhisperModel.from_pretrained(WHISPER_DIR, attn_implementation="sdpa").encoder.float()
        self.low, self.head = LowLayers(encoder).requires_grad_(False), Head(encoder)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(self.low(features))

    @staticmethod
    def path(name: str) -> Path:
        return WEIGHT_DIR / f"audio-{name}.pt"

    def load(self, name: str) -> "AudioModel":
        self.head.load_state_dict(torch.load(self.path(name), weights_only=True)["head"])
        return self.eval()


class Rows:
    """Reads chosen rows from a big .npy file. A memory map would do the same, and count 1.5 GB as ours."""

    def __init__(self, path: Path) -> None:
        shape = np.load(path, mmap_mode="r")
        self.shape, self.dtype, self.offset, self.file = shape.shape, shape.dtype, shape.offset, open(path, "rb")
        self.size = int(np.prod(self.shape[1:])) * self.dtype.itemsize

    def __getitem__(self, rows) -> np.ndarray:
        raw = b"".join(os.pread(self.file.fileno(), self.size, self.offset + int(i) * self.size) for i in rows)
        return np.frombuffer(raw, dtype=self.dtype).reshape(len(rows), *self.shape[1:])


def low_states(model: AudioModel, clips: Clips, name: str, batch: int = 16) -> Rows:
    """The frozen layers' output for every clip, worked out once and kept on disk as half floats."""
    path = STORE_DIR / "states" / f"{name}.npy"
    note = path.with_suffix(".json")
    stamp = {"clips": len(clips), "sound": hashlib.sha256(clips.sound).hexdigest()[:16]}
    if not note.exists() or json.loads(note.read_text()) != stamp:
        path.parent.mkdir(parents=True, exist_ok=True)
        out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(len(clips), STATES, WIDTH))
        with torch.inference_mode():
            for i in range(0, len(clips), batch):
                part = [clips.clip(k) for k in range(i, min(i + batch, len(clips)))]
                out[i:i + len(part)] = model.low(mel(part)).numpy().astype(np.float16)
        out.flush()
        note.write_text(json.dumps(stamp))              # written last: a run that was cut short starts again
    return Rows(path)
