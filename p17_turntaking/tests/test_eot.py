"""The end-of-turn data and scores. No download is needed."""
import numpy as np
import pytest

from p17_turntaking.eot.data import Clips, bundle, decisions
from p17_turntaking.eot.evaluate import FALLBACK_S, trade

FACTS = [{"done": False, "pause_s": 0.4, "group": "a"}, {"done": False, "pause_s": 1.0, "group": "a"}, {"done": True, "pause_s": 1.5, "group": "b"}]


def test_a_decision_sees_nothing_after_its_200_ms():
    row = {"id": "x", "language": "en", "cohort": "c", "silence_spans": [{"start": 1.0, "end": 1.1, "label": "hold"}, {"start": 2.0, "end": 2.5, "label": "hold"}, {"start": 4.0, "end": 5.5, "label": "eot"}],
           "words": [{"start": 0.1, "end": 0.9, "word": "my"}, {"start": 1.1, "end": 1.9, "word": "number"}, {"start": 3.0, "end": 3.9, "word": "is"}]}
    out = decisions(row)
    assert [end for end, _ in out] == [round(2.2 * 16000), round(4.2 * 16000)]          # the 100 ms gap is too short to decide in
    assert [f["done"] for _, f in out] == [False, True]
    assert out[0][1]["words"] == "my number"


def test_clips_keep_their_own_sound():
    clips = bundle([(np.full(n, n, dtype=np.int16), {"n": n}) for n in (3, 5, 2)])
    assert [len(clips.clip(i)) for i in range(3)] == [3, 5, 2]
    kept = clips.keep(lambda f: f["n"] != 5)
    assert isinstance(kept, Clips) and [round(float(kept.clip(i)[0]) * 32768) for i in range(2)] == [3, 2]


@pytest.mark.parametrize("timer_s, cut_in", [(0.3, 1.0), (0.8, 0.5), (1.2, 0.0)])
def test_a_longer_timer_cuts_in_less_and_waits_more(timer_s, cut_in):
    assert trade(None, FACTS, timer_s=timer_s) == (cut_in, timer_s)


def test_a_judge_that_is_always_right_waits_200_ms_and_never_cuts_in():
    assert trade(np.array([-1.0, -1.0, 1.0]), FACTS) == (0.0, pytest.approx(0.2))
    assert trade(np.array([-1.0, -1.0, -1.0]), FACTS) == (0.0, FALLBACK_S)


def test_sound_is_right_aligned():
    pytest.importorskip("transformers")
    from p17_turntaking.eot.audio_model import mel

    tone = np.sin(np.arange(16000) * 0.2).astype(np.float32)
    short = mel([tone])[0]
    assert short.shape == (80, 800)
    assert short[:, 710:790].mean() > short[:, :600].mean()
