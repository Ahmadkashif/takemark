# Third-party material

The code and docs in this repo are MIT-licensed (see `LICENSE`). No audio, dataset or model is committed.

**In this repo, made from other people's data**

| File | Made from | Licence |
|---|---|---|
| `p17_turntaking/outputs/script.json`, `align.txt`, and the `marks_*` results | Words and their times from 16 readings in LibriSpeech dev-clean and test-clean (Panayotov and others, 2015, openslr.org/12), read by LibriVox volunteers. Changed: cut, joined and aligned | CC BY 4.0 |
| `outputs/results/aligner.json` | Spoken digits from Speech Commands v0.02 (Warden, 2018), joined. Numbers only | CC BY 4.0 |
| `outputs/results/scores_*_test.npy` | Scores for clips in `pipecat-ai/smart-turn-data-v3.2-test`, 2 of its 10 files. Numbers only | CC BY 4.0 |
| `outputs/results/scores_*_pauses.npy` | Scores for clips in `livekit/eot-bench-data`, English. Numbers only | CC BY 4.0 |

ESC-50 (Piczak, 2015) is CC BY-NC. Its coughs and typing are used for counts only. No sound or picture of its clips is in this repo or in the deck.

**Models and data, downloaded at build time by `./vl -m p17_turntaking fetch` or taken from earlier builds**

| Item | Source on Hugging Face | Licence |
|---|---|---|
| Smart Turn v3.2, int8 | `pipecat-ai/smart-turn-v3` | BSD-2-Clause |
| Training clips, 5 of 83 files | `pipecat-ai/smart-turn-data-v3.2-train` | CC BY 4.0 |
| Whisper tiny, its encoder | `openai/whisper-tiny` | Apache-2.0 |
| SmolLM2-135M | `HuggingFaceTB/SmolLM2-135M` | Apache-2.0 |
| wav2vec2-base-960h (P13) | `facebook/wav2vec2-base-960h` | Apache-2.0 |
| faster-whisper `base.en` (P16) | `Systran/faster-whisper-base.en` | MIT |
| Kokoro-82M, ONNX (P5, P16) | `onnx-community/Kokoro-82M-v1.0-ONNX` | Apache-2.0 |
| Qwen2.5-0.5B-Instruct, 4-bit (P10, P16) | `Qwen/Qwen2.5-0.5B-Instruct` | Apache-2.0 |

**Used at run time, not distributed here**

aiortc (BSD-3-Clause) carries the WebRTC calls. `espeakng-loader` carries the espeak-ng library, which is GPL-3.0. Both are installed dependencies.

## Telemetry in onnxruntime

The shared environment has onnxruntime 1.31.1, which includes a client for Microsoft's telemetry collector and keeps a device ID and an event queue in `~/.cache/Microsoft/DeveloperTools/.onnxruntime/`. `./vl` sets `ORT_DISABLE_TELEMETRY=1`, so any run here that loads onnxruntime, directly or through another library, leaves it off. In a test with a fresh cache folder, that setting stopped it writing either file. Runs made before 24 December 2026 did not have it set.
