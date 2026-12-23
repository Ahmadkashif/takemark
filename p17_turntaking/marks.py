"""A take mark, and three ways to say when it was made.

What it is: a short message on the data channel: which take, which words, and
the moment. The moment is written down in three ways at once, so one run can
compare them. Each mark is sent several times and doubles are dropped by id.
Why it exists in a voice agent: "stop there" or "that word" only helps if both
sides agree on where "there" is, even when the message comes late.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np

from p17_turntaking import MODEL_RATE_HZ, NET_RATE_HZ
from p17_turntaking.net.jitter import unwrap

STAMPS = ("audio time", "wall clock", "arrival")
REPEATS, REPEAT_GAP_MS = 3, 40
SLATE_AT_S = (0.30, 0.70, 1.10)         # three slates, in case a packet of one is lost
SLATE_S = 0.12
SLATE_HZ = ((600, 2400), (2400, 600), (900, 3400))      # three different sweeps, so none is taken for another
TAKE_AT_S = 1.6                         # the reading starts here on the narrator's timeline


@dataclass
class Mark:
    id: str
    note: str
    rtp: float                          # RTP time in the director's ear at the click
    slate_rtp: float                    # RTP time of timeline zero, worked out from the slates heard
    first_rtp: int                      # RTP time of the first packet that arrived; only the fault uses it
    wall_s: float                       # the director's clock at the click


@dataclass
class Inbox:
    """The narrator's side: first copy wins, later copies are counted."""
    marks: dict[str, tuple[Mark, float]] = field(default_factory=dict)
    copies: int = 0

    def receive(self, text: str, now_s: float) -> bool:
        self.copies += 1
        mark = Mark(**json.loads(text))
        if mark.id in self.marks:
            return False
        self.marks[mark.id] = (mark, now_s)
        return True


def pack(mark: Mark) -> str:
    return json.dumps(asdict(mark))


# [S6] The slate: a known sound at a known place, so both sides can name the same instant.
def slate(n: int, rate_hz: int) -> np.ndarray:
    t = np.arange(int(SLATE_S * rate_hz)) / rate_hz
    low, high = SLATE_HZ[n]
    phase = 2 * np.pi * (low * t + (high - low) * t * t / (2 * SLATE_S))
    return (0.4 * np.sin(phase) * np.hanning(len(t))).astype(np.float32)


# [S5] Three answers to "where on the recording was that click?"
def positions(mark: Mark, arrived_s: float, narrator_started_s: float, count_from_first: bool = False) -> dict[str, float]:
    """Seconds on the narrator's timeline."""
    zero = mark.first_rtp if count_from_first else mark.slate_rtp
    return {"audio time": (unwrap(round(mark.rtp), round(zero)) - zero) / NET_RATE_HZ,
            "wall clock": mark.wall_s - narrator_started_s,
            "arrival": arrived_s - narrator_started_s}


def error_ms(position_s: float, mark: dict) -> float:
    """Signed: later than the word's start is positive."""
    return (position_s - TAKE_AT_S - mark["sample"] / MODEL_RATE_HZ) * 1000


def inside_word(position_s: float, mark: dict, slack_ms: float = 20) -> bool:
    """On the word, give or take one packet at its start."""
    at = (position_s - TAKE_AT_S) * MODEL_RATE_HZ
    return mark["sample"] - slack_ms * MODEL_RATE_HZ / 1000 <= at < mark["end_sample"]
