"""The answer key and the aligner's search, without the model."""
from __future__ import annotations

import numpy as np
import pytest

from p17_turntaking import REPO_DIR
from p17_turntaking.align import start_from_dip, viterbi
from p17_turntaking.script import digest, load


def spelled(path: list[int], tokens: list[int]) -> list[int]:
    return [t for i, t in enumerate(tokens) if 2 * i + 1 in path]


def test_viterbi_finds_the_only_sensible_path():
    log_probs = np.full((8, 4), -10.0)
    for t, token in enumerate([0, 1, 1, 0, 2, 0, 3, 0]):
        log_probs[t, token] = -0.01
    assert viterbi(log_probs, [1, 2, 3], blank=0) == [0, 1, 1, 2, 3, 4, 5, 6]


def test_a_double_letter_needs_a_blank_between():
    path = viterbi(np.log(np.full((5, 2), 0.5)), [1, 1], blank=0)
    assert 2 in path and spelled(path, [1, 1]) == [1, 1]


def test_a_long_text_does_not_overflow():
    tokens = [1 + i % 3 for i in range(300)]
    path = viterbi(np.log(np.full((700, 4), 0.25)), tokens, blank=0)
    assert len(path) == 700 and spelled(path, tokens) == tokens


def test_text_that_does_not_fit_is_refused():
    with pytest.raises(ValueError):
        viterbi(np.log(np.full((3, 4), 0.25)), [1, 2, 3, 1, 2], blank=0)


def test_start_is_where_the_level_climbs_out_of_the_dip():
    level = np.concatenate([np.full(40, -20.0), np.full(10, -60.0), np.full(50, -20.0)])      # 5 ms steps: a dip from 200 to 250 ms
    assert start_from_dip(level, 0.0, 0.30) == pytest.approx(0.25, abs=0.006)


@pytest.mark.parametrize("split,marks", [("dev", 20), ("test", 59)])
def test_the_key_is_the_one_that_was_frozen(split, marks):
    key, takes = load(split)
    assert key == digest(takes) == {"dev": "24ed45ef458e2944", "test": "5908d2998b3c078b"}[split]
    assert sum(len(t["marks"]) for t in takes) == marks
    assert len({t["reader"] for t in takes}) == len(takes)
    for take in takes:
        starts = [m["sample"] / 16_000 for m in take["marks"]]
        assert all(b - a >= 2 for a, b in zip(starts, starts[1:]))


def test_no_file_shows_a_home_folder():
    for path in [*REPO_DIR.glob("*.md"), *(REPO_DIR / "p17_turntaking/outputs").rglob("*.*")]:
        if path.suffix in {".md", ".txt", ".json", ".jsonl", ".csv"}:
            assert "/home/" not in path.read_text(), path.name
