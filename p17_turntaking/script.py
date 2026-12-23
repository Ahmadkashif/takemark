"""The takes, the words to mark and the truth, all fixed before any network run.

What it is: a seeded choice of LibriSpeech readers, one stretch of about 20 s
each, five words to mark in each, and where each word starts in samples. The
whole list is hashed. Every result stores that hash.
Why it exists in a voice agent: if the answer key can move after the test, the
test proves nothing.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from p17_turntaking.align import SURE
from p17_turntaking import MODEL_RATE_HZ, OUTPUT_DIR, SEED, SPEECH_DIR

SPLITS = {"dev": ("dev-clean", 4), "test": ("test-clean", 12)}
MARKS_PER_TAKE = 5
TAKE_S = (16.0, 26.0)
GAP_S = 0.35                            # silence put between two joined utterances
MIN_WORD_S, MIN_LETTERS, MIN_APART_S = 0.20, 4, 2.0
EDGE_S = 0.8                            # no mark this close to either end
SCRIPT_FILE = OUTPUT_DIR / "script.json"


def utterances(chapter: Path) -> list[tuple[Path, str]]:
    lines = next(chapter.glob("*.trans.txt")).read_text().splitlines()
    return [(chapter / f"{name}.flac", text) for name, text in (line.split(" ", 1) for line in lines)]


def choose_takes(split: str) -> list[list[tuple[Path, str]]]:
    """One stretch of whole, neighbouring utterances from each chosen reader."""
    from soundfile import info

    folder, count = SPLITS[split]
    random = np.random.default_rng(SEED)
    readers = sorted((p for p in (SPEECH_DIR / folder).iterdir() if p.is_dir()), key=lambda p: int(p.name))
    takes = []
    for i in random.permutation(len(readers)):
        chapters = sorted(p for p in readers[i].iterdir() if p.is_dir())
        lines = utterances(chapters[random.integers(len(chapters))])
        part, length = [], 0.0
        for path, text in lines:
            seconds = info(str(path)).duration
            if length + seconds > TAKE_S[1]:
                break
            part.append((path, text))
            length += seconds + GAP_S
            if length >= TAKE_S[0]:
                break
        if length >= TAKE_S[0]:
            takes.append(part)
        if len(takes) == count:
            return takes
    raise RuntimeError(f"only {len(takes)} readers fit")


@lru_cache(maxsize=32)
def take_audio(files: tuple[str, ...]) -> np.ndarray:
    """The clean take at 16 kHz."""
    from soundfile import read

    parts = []
    for name in files:
        parts += [read(str(SPEECH_DIR / name), dtype="float32")[0], np.zeros(int(GAP_S * MODEL_RATE_HZ), dtype=np.float32)]
    return np.concatenate(parts[:-1])


def pick_words(words: list[dict], length_s: float, random: np.random.Generator) -> list[int]:
    """Five clear words, spread out. Clear means long enough, not at an edge, and the aligner has no doubt."""
    good = [i for i, w in enumerate(words) if len(w["text"]) >= MIN_LETTERS and w["score"] >= SURE and w["end_s"] - w["start_s"] >= MIN_WORD_S
            and EDGE_S <= w["start_s"] <= length_s - EDGE_S]
    chosen: list[int] = []
    for i in random.permutation(good):
        if all(abs(words[i]["start_s"] - words[j]["start_s"]) >= MIN_APART_S for j in chosen):
            chosen.append(int(i))
        if len(chosen) == MARKS_PER_TAKE:
            break
    return sorted(chosen)


# [S8] The answer key: which word, and the sample where it starts.
def build(split: str, aligner) -> list[dict]:
    random, rows = np.random.default_rng([SEED, len(split)]), []
    for n, part in enumerate(choose_takes(split), 1):
        words, at_s, files = [], 0.0, [str(p.relative_to(SPEECH_DIR)) for p, _ in part]
        for path, text in part:
            audio = take_audio((str(path.relative_to(SPEECH_DIR)),))
            words += [{"text": w.text, "start_s": round(w.start_s + at_s, 4), "end_s": round(w.end_s + at_s, 4), "score": round(w.score, 3)} for w in aligner.words(audio, text)]
            at_s += len(audio) / MODEL_RATE_HZ + GAP_S
        marks = [{"id": f"{split}{n:02d}-{k}", "word": i, "sample": round(words[i]["start_s"] * MODEL_RATE_HZ), "end_sample": round(words[i]["end_s"] * MODEL_RATE_HZ),
                  "note": f"retake from '{' '.join(w['text'].lower() for w in words[i:i + 2])}'"} for k, i in enumerate(pick_words(words, at_s, random), 1)]
        rows.append({"id": f"{split}{n:02d}", "reader": files[0].split("/")[1], "files": files, "seconds": round(at_s - GAP_S, 2), "words": words, "marks": marks})
    return rows


def digest(takes: list[dict]) -> str:
    return hashlib.sha256(json.dumps(takes, sort_keys=True).encode()).hexdigest()[:16]


def freeze(split: str, takes: list[dict]) -> str:
    """Write the key once. It is refused if a different key is already there."""
    book = json.loads(SCRIPT_FILE.read_text()) if SCRIPT_FILE.exists() else {}
    if split in book and book[split]["hash"] != digest(takes):
        raise RuntimeError(f"the {split} key is frozen as {book[split]['hash']} and this one differs")
    book[split] = {"hash": digest(takes), "takes": takes}
    SCRIPT_FILE.write_text(json.dumps(book, indent=1) + "\n")
    return book[split]["hash"]


def load(split: str) -> tuple[str, list[dict]]:
    entry = json.loads(SCRIPT_FILE.read_text())[split]
    if digest(entry["takes"]) != entry["hash"]:
        raise RuntimeError(f"the {split} key was edited after it was frozen")
    return entry["hash"], entry["takes"]
