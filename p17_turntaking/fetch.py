"""Downloads: every file this build needs, pinned to a revision, checked by SHA-256.

What it is: a table of addresses. A file whose sum differs from
`checksums.json` is refused. Nothing here needs an account.
Why it exists in a voice agent: a benchmark means nothing if "the same model"
quietly changed.
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

from p17_turntaking import DATA_DIR, PACKAGE_DIR, SPEECH_DIR, STORE_DIR, WAV2VEC_DIR

CHECKSUM_FILE = PACKAGE_DIR / "checksums.json"
CLIENT_NAME = "dataset-fetch/1.0"
BLOCK_BYTES = 1 << 20
HF = "https://huggingface.co"
TRAIN_FILES, TEST_FILES = 5, 2
SMART_TURN = f"{HF}/pipecat-ai/smart-turn-v3/resolve/f766f81d3cfdf7737ac64aad813d91bbfd56bf93"
TRAIN = f"{HF}/datasets/pipecat-ai/smart-turn-data-v3.2-train/resolve/f8c95d284595defb6b88a715c356cbc5c31b7ad1"
TEST = f"{HF}/datasets/pipecat-ai/smart-turn-data-v3.2-test/resolve/dfc179241fee65b0efe81ca37786f41ce26f38ec"
PAUSES = f"{HF}/datasets/livekit/eot-bench-data/resolve/ae834af9e9bddf73d1f550c190aaeb99bf31f523"
WHISPER = f"{HF}/openai/whisper-tiny/resolve/169d4a4341b33bc18d8881c4b69c2e104e1cc0af"
SMOL = f"{HF}/HuggingFaceTB/SmolLM2-135M/resolve/93efa2f097d58c2a74874c7e644dbc9b0cee75a2"

GROUPS: dict[str, list[tuple[str, str]]] = {        # group -> [(path under STORE_DIR, address)]
    "smart-turn": [("smart-turn-v3.2-cpu.onnx", f"{SMART_TURN}/smart-turn-v3.2-cpu.onnx")],
    "whisper-tiny": [(f"whisper-tiny/{n}", f"{WHISPER}/{n}") for n in ("config.json", "model.safetensors", "preprocessor_config.json")],
    "smollm2": [(f"smollm2/{n}", f"{SMOL}/{n}") for n in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")],
    "eot-bench": [(f"raw/pauses-{i}.parquet", f"{PAUSES}/data/en/validation-0000{i}-of-00002.parquet") for i in range(2)],
    "test": [(f"raw/test-{i}.parquet", f"{TEST}/data/train-0000{i}-of-00010.parquet") for i in range(TEST_FILES)],
    "train": [(f"raw/train-{i}.parquet", f"{TRAIN}/data/train-0000{i}-of-00083.parquet") for i in range(TRAIN_FILES)],
}
BORROWED = {
    "LibriSpeech (P1, P14)": SPEECH_DIR / "test-clean",
    "wav2vec2 (P13)": WAV2VEC_DIR / "model.safetensors",
    "Kokoro (P5)": DATA_DIR / "kokoro_onnx",
    "Speech Commands": DATA_DIR / "speech_commands_v0.02",
    "ESC-50, numbers only": DATA_DIR / "esc50",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(BLOCK_BYTES):
            digest.update(block)
    return digest.hexdigest()


def known_sums() -> dict[str, str]:
    return json.loads(CHECKSUM_FILE.read_text()) if CHECKSUM_FILE.exists() else {}


def download(name: str, address: str) -> Path:
    path, digest = STORE_DIR / name, hashlib.sha256()
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    request = urllib.request.Request(address, headers={"User-Agent": CLIENT_NAME})
    with urllib.request.urlopen(request, timeout=60) as reply, part.open("wb") as out:
        while block := reply.read(BLOCK_BYTES):
            out.write(block)
            digest.update(block)
    sums = known_sums()
    if sums.setdefault(name, digest.hexdigest()) != digest.hexdigest():
        part.unlink()
        raise RuntimeError(f"{name}: the checksum differs from checksums.json, so the file was refused")
    part.rename(path)
    CHECKSUM_FILE.write_text(json.dumps(dict(sorted(sums.items())), indent=1) + "\n")
    return path


def used_up(name: str) -> bool:
    """A big file is deleted once its clips are taken out, and must not be fetched again."""
    return name.startswith("raw/") and (STORE_DIR / "clips" / (Path(name).stem + ".npz")).exists()


def run_fetch(args) -> None:
    for group, files in GROUPS.items():
        if args.only and group != args.only:
            continue
        for name, address in files:
            if not args.list and not used_up(name):
                download(name, address)
            path = STORE_DIR / name
            state = f"{path.stat().st_size / 1e6:8.1f} MB" if path.exists() else "clips taken" if used_up(name) else "    missing"
            print(f"  {group:12s} {state}  {name}", flush=True)
    for label, path in BORROWED.items():
        print(f"  borrowed     {'found' if path.exists() else 'MISSING':>11}  {label}")
