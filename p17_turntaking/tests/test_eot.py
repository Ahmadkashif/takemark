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


@pytest.mark.parametrize("move, sign", [(-6, -1), (6, 1)])
def test_pitch_slope_has_the_right_sign_and_size(move, sign):
    from p17_turntaking.eot.fusion import pitch_facts

    t = np.arange(16000) / 16000
    f0 = 150 * 2 ** (move * t / 12)
    slope, _, none = pitch_facts(np.sin(2 * np.pi * np.cumsum(f0) / 16000))
    assert none == 0 and np.sign(slope) == sign and abs(slope - move) < 1.5


def test_silence_has_no_pitch():
    from p17_turntaking.eot.fusion import pitch_facts

    assert pitch_facts(np.zeros(16000)) == (0.0, 0.0, 1.0)


def test_fusion_learns_which_judge_to_trust():
    from p17_turntaking.eot.fusion import fit, score

    rng = np.random.default_rng(0)
    done = rng.random(600) < 0.5
    x = np.column_stack([rng.normal(size=600) + 3 * done, rng.normal(size=600)])
    both = fit(x, done.astype(float), (0, 1))
    assert both["weights"][0] > 5 * abs(both["weights"][1])
    assert ((score(both, x) > 0) == done).mean() > 0.9


def test_choosing_on_one_half_and_scoring_on_the_other():
    from p17_turntaking.eot.evaluate import best_pair

    rng = np.random.default_rng(1)
    facts = [{"done": bool(k % 2), "pause_s": 3.5 if k % 2 else 0.9, "group": str(k)} for k in range(400)]
    sharp = np.array([4.0 if f["done"] else -4.0 for f in facts]) + rng.normal(size=400)
    out = best_pair(sharp, facts, most_cut_in=0.05)
    assert 100 < len(out["test"]) < 300
    assert out["cut_in"] <= 0.1 and out["wait_s"] < 0.4                 # knows the answer, so it waits 200 ms almost always


def test_rows_reads_the_same_numbers_as_the_file(tmp_path):
    from p17_turntaking.eot.audio_model import Rows

    x = np.random.default_rng(0).normal(size=(9, 4, 3)).astype(np.float16)
    np.save(tmp_path / "x.npy", x)
    assert np.array_equal(Rows(tmp_path / "x.npy")[np.array([7, 0, 3])], x[[7, 0, 3]])


def test_load_joins_files_and_can_take_one_language(tmp_path, monkeypatch):
    from p17_turntaking.eot import data

    monkeypatch.setattr(data, "CLIP_DIR", tmp_path)
    clip = lambda n, language: (np.full(n, n, dtype=np.int16), {"id": n, "language": language})
    data.save(bundle([clip(3, "en"), clip(5, "es")]), tmp_path / "train-0.npz")
    data.save(bundle([clip(2, "es"), clip(4, "en")]), tmp_path / "train-1.npz")
    for language, want in ((None, [3, 5, 2, 4]), ("en", [3, 4])):
        clips = data.load("train", language)
        assert [f["id"] for f in clips.facts] == want
        assert [round(float(clips.clip(i)[-1]) * 32768) for i in range(len(want))] == want == [len(clips.clip(i)) for i in range(len(want))]


def test_frozen_fusion_is_refused_when_a_model_under_it_has_changed(tmp_path, monkeypatch):
    from p17_turntaking.eot import fusion

    monkeypatch.setattr(fusion, "SETTINGS", tmp_path / "fusion.json")
    monkeypatch.setattr(fusion, "fingerprint", lambda kind, name: "before")
    fusion.save({"mix": {"use": [0]}}, "main", 397)
    assert fusion.load_models("main") == {"mix": {"use": [0]}}
    monkeypatch.setattr(fusion, "fingerprint", lambda kind, name: "after")
    with pytest.raises(SystemExit):
        fusion.load_models("main")
