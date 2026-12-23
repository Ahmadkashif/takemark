"""Is the speaker finished? Asked of the words alone.

What it is: Whisper writes down what was said, and a small language model with
LoRA says whether it sounds complete.
Why it exists in a voice agent: "my number is" is not finished, however far
the voice falls. The transcripts can hold private details that people spoke,
so they stay in the data folder and are never printed or committed.
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch
from torch import nn

from p17_turntaking import SEED, STORE_DIR
from p17_turntaking.eot.audio_model import WEIGHT_DIR, is_held_back
from p17_turntaking.eot.data import LAST_S, Clips, load
from p17_turntaking.eot.evaluate import score_table

LM_DIR, WORD_DIR = STORE_DIR / "smollm2", STORE_DIR / "words"
WINDOW_S = int(LAST_S) + 2              # Whisper wants a second of silence after the speech
TRAIN_CLIPS = 2000
MOST_TOKENS = 64                        # the end of the sentence is what matters, so the start is cut
RANK, SPREAD, BATCH, LEARN_LORA, LEARN_JUDGE = 8, 16, 16, 2e-4, 1e-3


def chosen(split: str, most: int = TRAIN_CLIPS) -> Clips:
    """English only. For training: every held-back clip, then others in a fixed random order."""
    clips = load(split, "en")
    if split != "train":
        return clips
    order = np.random.default_rng(SEED).permutation(len(clips))
    first = sorted(order, key=lambda i: not is_held_back(clips.facts[i]))[:most]
    ids = {clips.facts[i]["id"] for i in first}
    return clips.keep(lambda f: f["id"] in ids)


def saved_words(split: str) -> dict[str, str]:
    path = WORD_DIR / f"{split}.jsonl"
    return {r["id"]: r["text"] for r in map(json.loads, path.read_text().splitlines())} if path.exists() else {}


def run_words(args) -> None:
    """Write down every clip once. It can be stopped and started again."""
    from p16_agent.stt import Whisper

    WORD_DIR.mkdir(parents=True, exist_ok=True)
    stt = Whisper(threads=args.threads, hint=False, window_s=WINDOW_S)
    for split in args.splits:
        clips, have, begin = chosen(split), saved_words(split), time.monotonic()
        todo = [i for i, f in enumerate(clips.facts) if f["id"] not in have]
        with open(WORD_DIR / f"{split}.jsonl", "a") as out:
            for i in todo:
                text = stt.recognize((clips.clip(i) * 32767).astype("<i2").tobytes())
                out.write(json.dumps({"id": clips.facts[i]["id"], "text": text}) + "\n")
                out.flush()
        spent = time.monotonic() - begin
        print(f"{split:<8}{len(clips):>6} clips, {len(todo)} written down now, {1000 * spent / max(1, len(todo)):.0f} ms each", flush=True)
    stt.close()


class TextModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModel, AutoTokenizer

        torch.manual_seed(SEED)
        self.tokenizer = AutoTokenizer.from_pretrained(LM_DIR)
        self.tokenizer.truncation_side = "left"
        self.tokenizer.pad_token = self.tokenizer.pad_token or self.tokenizer.eos_token
        base = AutoModel.from_pretrained(LM_DIR, dtype=torch.float32)
        self.lm = get_peft_model(base, LoraConfig(r=RANK, lora_alpha=SPREAD, target_modules=["q_proj", "v_proj"], lora_dropout=0.05))
        self.judge = nn.Linear(base.config.hidden_size, 1)

    def forward(self, texts: list[str]) -> torch.Tensor:
        """Reads left to right, so the state after the last word has seen every word."""
        batch = self.tokenizer([t or " " for t in texts], return_tensors="pt", padding=True, truncation=True, max_length=MOST_TOKENS, padding_side="right")
        states = self.lm(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
        last = batch["attention_mask"].sum(1) - 1
        return self.judge(states[torch.arange(len(texts)), last]).squeeze(-1)

    def learned(self) -> dict[str, torch.Tensor]:
        names = {name for name, p in self.named_parameters() if p.requires_grad}
        return {name: value for name, value in self.state_dict().items() if name in names}

    def load(self, name: str) -> "TextModel":
        self.load_state_dict(torch.load(WEIGHT_DIR / f"text-{name}.pt", weights_only=True), strict=False)
        return self.eval()


def predict(model: TextModel, texts: list[str], batch: int = 32) -> np.ndarray:
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(texts[i:i + batch]).numpy() for i in range(0, len(texts), batch)])


# [S26] Only the small LoRA matrices learn. The language model's own weights stay as they were.
def run_train_text(args) -> None:
    torch.set_num_threads(args.threads)
    facts, words = chosen("train").facts, saved_words("train")     # the sound is let go here
    if missing := sum(f["id"] not in words for f in facts):
        raise SystemExit(f"{missing} clips have no words yet: run `eot words`")
    texts, done = [words[f["id"]] for f in facts], np.array([f["done"] for f in facts], dtype=np.float32)
    held = np.array([is_held_back(f) for f in facts])
    train_rows, held_rows = np.flatnonzero(~held), np.flatnonzero(held)
    model = TextModel()
    lora = [p for p in model.lm.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW([{"params": lora, "lr": LEARN_LORA}, {"params": model.judge.parameters(), "lr": LEARN_JUDGE}])
    print(f"{len(train_rows)} clips to learn from, {len(held_rows)} held back, {sum(p.numel() for p in lora):,} LoRA parameters", flush=True)
    WEIGHT_DIR.mkdir(parents=True, exist_ok=True)
    best, begin = float("inf"), time.monotonic()
    for epoch in range(args.epochs):
        spent = time.monotonic() - begin
        if epoch and spent + spent / epoch > args.minutes * 60:
            print("time is up")
            break
        torch.manual_seed(SEED + epoch)
        order, losses = np.random.default_rng([SEED, epoch]).permutation(train_rows), []
        model.train()
        for i in range(0, len(order), BATCH):
            rows = order[i:i + BATCH]
            loss = nn.functional.binary_cross_entropy_with_logits(model([texts[k] for k in rows]), torch.from_numpy(done[rows]))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            losses.append(loss.item())
            if len(losses) == 5 and not epoch and (full := (time.monotonic() - begin) / 5 * len(order) / BATCH) > args.minutes * 60:
                raise SystemExit(f"one epoch would take about {full / 60:.0f} minutes, more than --minutes {args.minutes}. Nothing was saved.")
        guess = predict(model, [texts[k] for k in held_rows])
        held_loss = float(np.logaddexp(0, np.where(done[held_rows] > 0, -guess, guess)).mean())
        if held_loss < best:
            best = held_loss
            torch.save(model.learned(), WEIGHT_DIR / f"text-{args.name}.pt")
        print(f"epoch {epoch + 1}: loss {np.mean(losses):.3f}, held back {held_loss:.3f}, right {((guess > 0) == (done[held_rows] > 0)).mean():.1%}, "
              f"{time.monotonic() - begin:.0f} s", flush=True)
    best_guess = predict(model.load(args.name), [texts[k] for k in held_rows])
    print(score_table({"text, held back": (best_guess, [facts[i] for i in held_rows])}))
