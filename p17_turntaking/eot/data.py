"""Clips for the end-of-turn model: the last 8 seconds before each decision.

What it is: takes the English and Spanish clips out of the big downloads,
at 16 kHz, with their labels, and then deletes the download.
Why it exists in a voice agent: a model is only as honest as its test. The
training clips are mostly synthetic. The pauses in `pauses` are real people.
"""
from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from p17_turntaking import MODEL_RATE_HZ, STORE_DIR

LAST_S = 8.0                            # what Smart Turn reads too
QUIET_S = 0.2                           # a real detector fires this long into a pause
LANGUAGES = {"eng": "en", "en": "en", "spa": "es", "es": "es"}
CLIP_DIR, RAW_DIR = STORE_DIR / "clips", STORE_DIR / "raw"
BATCH = 16


@dataclass
class Clips:
    """Many clips in one array, with one row of facts each."""

    sound: np.ndarray                   # int16, end to end
    ends: np.ndarray
    facts: list[dict]

    def __len__(self) -> int:
        return len(self.facts)

    def clip(self, i: int) -> np.ndarray:
        return self.sound[self.ends[i - 1] if i else 0:self.ends[i]].astype(np.float32) / 32768

    def keep(self, wanted) -> "Clips":
        chosen = [i for i, fact in enumerate(self.facts) if wanted(fact)]
        return bundle([(self.sound[self.ends[i - 1] if i else 0:self.ends[i]], self.facts[i]) for i in chosen])


def bundle(rows: list[tuple[np.ndarray, dict]]) -> Clips:
    sound = np.concatenate([x for x, _ in rows]) if rows else np.zeros(0, dtype=np.int16)
    return Clips(sound, np.cumsum([len(x) for x, _ in rows], dtype=np.int64), [fact for _, fact in rows])


def decode(raw: bytes) -> np.ndarray:
    import soundfile
    import soxr

    x, rate = soundfile.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    x = x.mean(1)
    x = x if rate == MODEL_RATE_HZ else soxr.resample(x, rate, MODEL_RATE_HZ)
    return (np.clip(x, -1, 1) * 32767).astype(np.int16)


# [S22] One decision: what was heard up to 200 ms into the silence, and never what came after.
def decisions(row: dict) -> list[tuple[int, dict]]:
    """(end sample, facts) for each place where someone must decide."""
    if "silence_spans" not in row:
        return [(-1, {"id": row["id"], "group": row["id"], "done": bool(row["endpoint_bool"]), "language": LANGUAGES[row["language"]],
                      "synthetic": bool(row["synthetic"]), "source": row["dataset"], "filler": bool(row["endfiller"])})]
    spans = [s for s in row["silence_spans"] if s["end"] - s["start"] >= QUIET_S - 1e-6]
    return [(round((s["start"] + QUIET_S) * MODEL_RATE_HZ), {
        "id": f"{row['id']}#{k}", "group": row["id"], "done": s["label"] == "eot", "language": LANGUAGES[row["language"]], "synthetic": False, "source": "eot-bench",
        "cohort": row["cohort"], "pause_s": round(s["end"] - s["start"], 3), "words": " ".join(w["word"] for w in row["words"] if w["end"] <= s["start"] + QUIET_S)})
        for k, s in enumerate(spans)]


def take_out(path: Path) -> Clips:
    import pyarrow.parquet as pq

    rows = []
    for batch in pq.ParquetFile(path).iter_batches(BATCH):
        for row in batch.to_pylist():
            if row["language"] not in LANGUAGES:
                continue
            sound = decode(row["audio"]["bytes"])
            for end, facts in decisions(row):
                part = sound if end < 0 else sound[:end]
                rows.append((part[-round(LAST_S * MODEL_RATE_HZ):], facts))
    return bundle(rows)


def save(clips: Clips, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part.npz")
    np.savez(part, sound=clips.sound, ends=clips.ends, facts=np.frombuffer(json.dumps(clips.facts).encode(), dtype=np.uint8))
    part.rename(path)


def load_file(path: Path) -> Clips:
    with np.load(path) as f:
        return Clips(f["sound"], f["ends"], json.loads(f["facts"].tobytes()))


def load(split: str, language: str | None = None) -> Clips:
    """`train`, `test` or `pauses`. Each file is copied into its place and let go, so memory holds the sound about once."""
    paths = sorted(CLIP_DIR.glob(f"{split}-?.npz"))
    if not paths:
        raise SystemExit(f"no {split} clips yet: run `fetch`, then `eot clips`")
    tables = []
    for path in paths:
        with np.load(path) as f:
            facts, ends = json.loads(f["facts"].tobytes()), f["ends"]
        tables.append((path, facts, ends, [i for i, x in enumerate(facts) if language in (None, x["language"])]))
    lengths = [np.diff(ends, prepend=0)[rows] for _, _, ends, rows in tables]
    out = Clips(np.zeros(int(sum(n.sum() for n in lengths)), dtype=np.int16), np.cumsum(np.concatenate(lengths)).astype(np.int64), [facts[i] for _, facts, _, rows in tables for i in rows])
    at = 0
    for path, _, ends, rows in tables:
        with np.load(path) as f:
            sound = f["sound"]
        for i in rows:
            part = sound[ends[i - 1] if i else 0:ends[i]]
            out.sound[at:at + len(part)] = part
            at += len(part)
    return out


def run_clips(args) -> None:
    for path in sorted(RAW_DIR.glob("*.parquet")):
        saved = CLIP_DIR / (path.stem + ".npz")
        if not saved.exists():
            save(take_out(path), saved)
        if len(load_file(saved)) and not args.keep:     # reads it back before the download goes
            path.unlink()
        print(f"  {path.stem:<10} {len(load_file(saved)):>6} clips", flush=True)
    for split in ("train", "test", "pauses"):
        clips = load(split)
        for language in ("en", "es"):
            facts = [f for f in clips.facts if f["language"] == language]
            if facts:
                print(f"{split:<8}{language}  {len(facts):>5} decisions, {sum(f['done'] for f in facts):>5} finished, {sum(f['synthetic'] for f in facts):>5} synthetic, "
                      f"{len({f['group'] for f in facts}):>5} recordings")
