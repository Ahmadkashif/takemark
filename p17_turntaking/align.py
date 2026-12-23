"""When does each word start? CTC forced alignment.

What it is: wav2vec2 gives a score for every letter, every 20 ms. We already
know the text, so we look for the best path that spells exactly that text.
The frame where a word's first letter begins is the word's start.
Why it exists in a voice agent: a mark is only "on the word" if we know where
the word is. This is the truth that every network run is judged against.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from p17_turntaking import DATA_DIR, MODEL_RATE_HZ, SEED, SPEECH_DIR, WAV2VEC_DIR

HOP = 320                               # samples per wav2vec2 frame: 20 ms
BLANK, SPACE = "<pad>", "|"
LEVEL_MS = 5
LOOK_BACK_S, LOOK_ON_S = 0.25, 0.02     # how far around the first letter the start is searched
RISE = 0.25                             # the word begins when the level has climbed this share out of the dip

@dataclass(frozen=True)
class Word:
    text: str
    start_s: float
    end_s: float
    score: float                        # mean log probability of its letters


# [S8] The best path that spells the known text: stay, or move on by one or two.
def viterbi(log_probs: np.ndarray, tokens: list[int], blank: int) -> list[int]:
    """The state at every frame. States are blank, t1, blank, t2, blank, ..."""
    states = [blank]
    for token in tokens:
        states += [token, blank]
    score = np.full(len(states), -np.inf)
    score[:2] = log_probs[0, states[:2]]
    back = np.zeros((len(log_probs), len(states)), dtype=np.int8)
    ids = np.array(states)
    may_skip = np.zeros(len(states), dtype=bool)        # over a blank, between two different letters
    may_skip[3::2] = ids[3::2] != ids[1:-2:2]
    for t in range(1, len(log_probs)):
        one = np.concatenate([[-np.inf], score[:-1]])
        two = np.where(may_skip, np.concatenate([[-np.inf, -np.inf], score[:-2]]), -np.inf)
        options = np.stack([score, one, two])
        back[t] = options.argmax(axis=0)
        score = options.max(axis=0) + log_probs[t, ids]
    at = len(states) - 1 if score[-1] >= score[-2] else len(states) - 2
    if not np.isfinite(score[at]):
        raise ValueError("the text does not fit in this much audio")
    path = [at]
    for t in range(len(log_probs) - 1, 0, -1):
        path.append(path[-1] - int(back[t, path[-1]]))
    return path[::-1]


def levels_db(audio: np.ndarray) -> np.ndarray:
    size = MODEL_RATE_HZ * LEVEL_MS // 1000
    return 20 * np.log10(np.sqrt((audio[:len(audio) // size * size].reshape(-1, size) ** 2).mean(axis=1)) + 1e-5)


# [S8] CTC names a letter once it is sure, which is late. The dip before it is where the word begins.
def start_from_dip(level: np.ndarray, before_s: float, letter_s: float) -> float:
    """The quietest point between the last word and this word's first letter, then the first real rise."""
    low = max(before_s, letter_s - LOOK_BACK_S)
    a = int(low * 1000 / LEVEL_MS)
    b = max(int((letter_s + LOOK_ON_S) * 1000 / LEVEL_MS), a + 1)
    part = np.convolve(level, np.ones(3) / 3, "same")[a:b]
    if not len(part):
        return letter_s
    dip = int(part.argmin())
    risen = np.flatnonzero(part[dip:] > part[dip] + RISE * (part.max() - part[dip]))
    return (a + dip + (int(risen[0]) if len(risen) else 0)) * LEVEL_MS / 1000


class Aligner:
    def __init__(self) -> None:
        import json

        import torch
        from transformers import Wav2Vec2ForCTC

        self.torch = torch
        torch.set_num_threads(1)
        self.vocab = json.loads((WAV2VEC_DIR / "vocab.json").read_text())
        self.model = Wav2Vec2ForCTC.from_pretrained(str(WAV2VEC_DIR), local_files_only=True).eval()

    def log_probs(self, audio: np.ndarray) -> np.ndarray:
        x = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)
        with self.torch.inference_mode():
            logits = self.model(self.torch.from_numpy(x.astype(np.float32))[None]).logits[0]
            return logits.log_softmax(-1).numpy()

    def words(self, audio: np.ndarray, text: str, dip: bool = True) -> list[Word]:
        log_probs = self.log_probs(audio)
        words = text.upper().split()
        letters = [(self.vocab[c], w) for w, word in enumerate(words) for c in (word + SPACE if w < len(words) - 1 else word)]
        path = viterbi(log_probs, [t for t, _ in letters], self.vocab[BLANK])
        found = [[] for _ in words]
        for frame, state in enumerate(path):
            if state % 2 and letters[state // 2][0] != self.vocab[SPACE]:
                token, word = letters[state // 2]
                found[word].append((frame, log_probs[frame, token]))
        seconds, level, out = HOP / MODEL_RATE_HZ, levels_db(audio), []
        for word, frames in zip(words, found):
            start, end = frames[0][0] * seconds, (frames[-1][0] + 1) * seconds
            if dip:
                start = start_from_dip(level, out[-1].end_s if out else 0.0, start)
            out.append(Word(word, round(start, 4), round(end, 4), float(np.mean([s for _, s in frames]))))
        return out


# ---- how good is it? Words joined at points we chose --------------------------------------------

DIGITS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
SPEECH_FLOOR_DB = -30                   # a word begins where its level first passes this, against its own peak
WORDS_PER_STRIP, STRIPS = 6, 40
QUIET_DB, CLIP_S = -45, (0.25, 0.75)    # a clip's quietest tenth against its peak, and how long one digit may last
OPENING_S = 10
SURE = -0.5                             # mean log probability per letter; below this the model doubts the word was said


def trim(audio: np.ndarray, floor_db: float = SPEECH_FLOOR_DB) -> np.ndarray:
    """Cut to the sound itself, judged on 5 ms levels."""
    size = MODEL_RATE_HZ // 200
    level = np.sqrt((audio[:len(audio) // size * size].reshape(-1, size) ** 2).mean(axis=1))
    loud = np.flatnonzero(level > level.max() * 10 ** (floor_db / 20))
    return audio[loud[0] * size:(loud[-1] + 1) * size]


def is_clean(audio: np.ndarray, sound: np.ndarray) -> bool:
    """A usable clip: quiet around the word, and a word's length. The aligner has no say in this."""
    size = MODEL_RATE_HZ // 200
    level = np.sqrt((audio[:len(audio) // size * size].reshape(-1, size) ** 2).mean(axis=1))
    quiet_db = 20 * np.log10(np.percentile(level, 10) / level.max() + 1e-9)
    return quiet_db <= QUIET_DB and CLIP_S[0] <= len(sound) / MODEL_RATE_HZ <= CLIP_S[1]


# [S8] Speech with starts we chose ourselves, so the aligner can be marked right or wrong.
def joined_strip(random: np.random.Generator, any_clip: bool = False) -> tuple[np.ndarray, str, list[float]]:
    """Six spoken digits back to back. We know every join to the sample."""
    from p01_phoneline.io import load_audio

    parts, starts, names, at = [], [], [], MODEL_RATE_HZ // 4
    while len(parts) < WORDS_PER_STRIP:
        name = str(random.choice(DIGITS))
        files = digit_files(name)
        whole = load_audio(files[random.integers(len(files))])[0].astype(np.float32)
        sound = trim(whole)
        if not any_clip and not is_clean(whole, sound):
            continue
        starts.append(at / MODEL_RATE_HZ)
        names.append(name)
        parts.append(sound / max(np.abs(sound).max(), 1e-3) * 0.5)
        at += len(sound)
    quiet = random.normal(0, 1e-3, MODEL_RATE_HZ // 4).astype(np.float32)
    return np.concatenate([quiet, *parts, quiet]), " ".join(names), starts


@lru_cache
def digit_files(name: str) -> list:
    return sorted((DATA_DIR / "speech_commands_v0.02" / name).glob("*.wav"))


def check_digits(aligner: Aligner, strips: int = STRIPS, seed: int = SEED, any_clip: bool = False, dip: bool = True) -> dict[str, np.ndarray]:
    """Rows of (signed start error in ms, score). One half chose the dip rule and the other tests it."""
    random, halves = np.random.default_rng(seed), ([], [])
    for n in range(strips):
        audio, text, starts = joined_strip(random, any_clip)
        halves[n % 2].extend(((w.start_s - s) * 1000, w.score) for w, s in zip(aligner.words(audio, text, dip), starts))
    return {"calibration": np.array(halves[0]), "test": np.array(halves[1])}


def check_openings(aligner: Aligner, count: int = 60, seed: int = SEED) -> np.ndarray:
    """The same question on audiobook speech: the first word of an utterance against its first sound. Rows of (error, score)."""
    from soundfile import read

    random, size, rows = np.random.default_rng(seed), MODEL_RATE_HZ // 200, []
    books = sorted((SPEECH_DIR / "dev-clean").glob("*/*/*.trans.txt"))
    for i in random.permutation(len(books)):
        lines = [line.split(" ", 1) for line in books[i].read_text().splitlines()]
        name, text = lines[random.integers(len(lines))]
        audio = read(str(books[i].parent / f"{name}.flac"), dtype="float32")[0]
        if len(audio) > OPENING_S * MODEL_RATE_HZ:
            continue
        level = np.sqrt((audio[:len(audio) // size * size].reshape(-1, size) ** 2).mean(axis=1))
        first_s = np.flatnonzero(level > level.max() * 10 ** (SPEECH_FLOOR_DB / 20))[0] * size / MODEL_RATE_HZ
        word = aligner.words(audio, text)[0]
        rows.append(((word.start_s - first_s) * 1000, word.score))
        if len(rows) == count:
            break
    return np.array(rows)
