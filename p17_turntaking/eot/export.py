"""The audio model as one small int8 file, checked against the original.

What it is: PyTorch to ONNX, then the big matrices squeezed from 32 bits to 8.
Why it exists in a voice agent: it runs in every pause of every call, next to
Whisper and the voice. Each millisecond here is silence that the caller hears.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from p17_turntaking.eot.audio_model import MEL_FRAMES, WEIGHT_DIR, AudioModel, mel
from p17_turntaking.eot.data import Clips, load
from p17_turntaking.eot.evaluate import SMART_TURN, cached, score_table

INPUT, OPSET = "input_features", 17
WARM_UP = 5


def file_of(name: str, bits: str) -> Path:
    return WEIGHT_DIR / f"audio-{name}-{bits}.onnx"


# [S28] The old exporter, because the new one needs a package this shared environment doesn't have.
def export(name: str) -> tuple[Path, Path]:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    full, small = file_of(name, "fp32"), file_of(name, "int8")
    model = AudioModel().load(name)
    torch.onnx.export(model, (torch.zeros(1, 80, MEL_FRAMES),), str(full), input_names=[INPUT], output_names=["logit"],
                      dynamic_axes={INPUT: {0: "clips"}, "logit": {0: "clips"}}, opset_version=OPSET, dynamo=False)
    quantize_dynamic(str(full), str(small), weight_type=QuantType.QInt8, per_channel=True, op_types_to_quantize=["MatMul"])
    return full, small


def session(path: Path, threads: int):
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
    return onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def onnx_scores(path: Path, clips: Clips, batch: int = 8) -> np.ndarray:
    run = session(path, 1)
    return np.concatenate([run.run(None, {INPUT: mel([clips.clip(k) for k in range(i, min(i + batch, len(clips)))]).numpy()})[0].reshape(-1) for i in range(0, len(clips), batch)])


def times(path: Path, clips: Clips, threads: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    """(ms to turn sound into a picture, ms in the model), one clip at a time as in a call."""
    run, rows = session(path, threads), []
    for i in range(count + WARM_UP):
        sound = clips.clip(i % len(clips))
        a = time.perf_counter()
        picture = mel([sound]).numpy()
        b = time.perf_counter()
        run.run(None, {INPUT: picture})
        rows.append((1000 * (b - a), 1000 * (time.perf_counter() - b)))
    return tuple(np.array(rows[WARM_UP:]).T)


def run_export(args) -> None:
    from p17_turntaking.eot.fusion import audio_scores, fingerprint

    torch.set_num_threads(1)
    full, small = export(args.name)
    clips, mark = load("test", "en"), fingerprint("audio", args.name)
    torch_logits = audio_scores(clips, "test", args.name)
    small_logits = cached(f"audio-{args.name}-{mark}-int8_test", lambda: onnx_scores(small, clips))
    print(score_table({"32-bit, PyTorch": (torch_logits, clips.facts), "int8, ONNX": (small_logits, clips.facts)}))
    print(f"same answer on {((torch_logits > 0) == (small_logits > 0)).mean():.1%} of clips")
    print(f"\n{'one clip at a time':<22}{'MB':>7}{'threads':>9}{'sound to picture':>19}{'model p50':>12}{'p95':>8}")
    for label, path in (("32-bit", full), ("int8", small), ("Smart Turn v3.2", SMART_TURN)):
        for threads in args.threads:
            picture, model = times(path, clips, threads, args.count)
            print(f"{label:<22}{path.stat().st_size / 1e6:>7.1f}{threads:>9}{np.median(picture):>16.1f} ms{np.median(model):>9.1f} ms{np.quantile(model, 0.95):>5.1f} ms")
