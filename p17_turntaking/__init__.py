"""Takemark: a director's click in one city stays pinned to a word recorded in another.

P17 of the voice AI study track, "Turn-taking Over the Network". Two halves:

* the network: audio and take marks over WebRTC and over a WebSocket, through
  a relay that loses, delays and reorders packets on purpose;
* the turn: when has a person finished, and when is "mm-hmm" not an interruption?

Everything binds 127.0.0.1. No microphone is ever opened.
"""
from __future__ import annotations

import os

# One thread per process keeps timing steady next to other work. Set before numpy or torch is imported.
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = os.environ.get("P17_THREADS", "1")

from pathlib import Path  # noqa: E402

LOOPBACK = "127.0.0.1"
NET_RATE_HZ = 48_000                    # the Opus clock: RTP time counts these samples
MODEL_RATE_HZ = 16_000                  # what the speech models hear
FRAME_MS = 20
NET_FRAME = NET_RATE_HZ * FRAME_MS // 1000          # 960 samples
SEED = 17

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_DIR = PACKAGE_DIR.parent
OUTPUT_DIR = PACKAGE_DIR / "outputs"
RESULT_DIR = OUTPUT_DIR / "results"
DATA_DIR = REPO_DIR / "data"
STORE_DIR = DATA_DIR / "p17_takemark"
SPEECH_DIR = DATA_DIR / "LibriSpeech"
WAV2VEC_DIR = DATA_DIR / "p13_telephony/models/wav2vec2"      # P13's download, read-only
SHARED_CORES = "8 logical CPUs that share physical cores with other work"


def shown(path: Path) -> str:
    """A path as printed: from the repo folder, never from the home folder."""
    try:
        return str(Path(path).absolute().relative_to(REPO_DIR))
    except ValueError:
        return Path(path).name
