"""Trains the audio head. Stops when its time is up and goes on from the last epoch."""
from __future__ import annotations

import time

import numpy as np
import torch

from p17_turntaking import SEED
from p17_turntaking.eot.audio_model import AudioModel, is_held_back, low_states
from p17_turntaking.eot.data import load
from p17_turntaking.eot.evaluate import score_table

BATCH, LEARN_LAYERS, LEARN_HEAD, DECAY = 32, 3e-5, 5e-4, 0.01


def predict(model: AudioModel, states: np.ndarray, rows: np.ndarray, batch: int = 64) -> np.ndarray:
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model.head(torch.from_numpy(states[rows[i:i + batch]].astype(np.float32))).numpy() for i in range(0, len(rows), batch)])


# [S24] The epoch that does best on clips held back from training is the one that is kept.
def run_train_audio(args) -> None:
    torch.set_num_threads(args.threads)
    clips = load("train", args.languages[0] if len(args.languages) == 1 else None)
    model = AudioModel()
    states = low_states(model, clips, "train-" + "-".join(sorted(args.languages)))
    if args.states_only:
        print(f"saved the frozen layers' output for {len(clips)} clips")
        return
    clips.sound = np.zeros(0, dtype=np.int16)           # 1 GB that is not needed any more
    done = np.array([f["done"] for f in clips.facts], dtype=np.float32)
    held = np.array([is_held_back(f) for f in clips.facts])
    train_rows, held_rows = np.flatnonzero(~held), np.flatnonzero(held)
    groups = [{"params": [*model.head.layers.parameters(), *model.head.norm.parameters()], "lr": LEARN_LAYERS},
              {"params": [*model.head.weigh.parameters(), *model.head.judge.parameters()], "lr": LEARN_HEAD}]
    optimiser = torch.optim.AdamW(groups, weight_decay=DECAY)
    going = AudioModel.path(args.name + "-going")
    going.parent.mkdir(parents=True, exist_ok=True)
    first, best, begin = 0, float("inf"), time.monotonic()
    if going.exists():
        saved = torch.load(going, weights_only=True)
        model.head.load_state_dict(saved["head"])
        optimiser.load_state_dict(saved["optimiser"])
        first, best = saved["epoch"], saved["best"]
    print(f"{len(train_rows)} clips to learn from, {len(held_rows)} held back, starting at epoch {first + 1}", flush=True)
    for epoch in range(first, args.epochs):
        spent = time.monotonic() - begin
        if epoch > first and spent + spent / (epoch - first) > args.minutes * 60:
            print("time is up; run it again to go on")
            break
        torch.manual_seed(SEED + epoch)
        order, losses = np.random.default_rng([SEED, epoch]).permutation(train_rows), []
        model.head.train()
        for i in range(0, len(order), BATCH):
            rows = np.sort(order[i:i + BATCH])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model.head(torch.from_numpy(states[rows].astype(np.float32))), torch.from_numpy(done[rows]))
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.head.parameters(), 1.0)
            optimiser.step()
            losses.append(loss.item())
        guess = predict(model, states, held_rows)
        held_loss = float(np.logaddexp(0, np.where(done[held_rows] > 0, -guess, guess)).mean())
        if held_loss < best:
            best = held_loss
            torch.save({"head": model.head.state_dict(), "epoch": epoch + 1}, AudioModel.path(args.name))
        torch.save({"head": model.head.state_dict(), "optimiser": optimiser.state_dict(), "epoch": epoch + 1, "best": best}, going)
        print(f"epoch {epoch + 1}: loss {np.mean(losses):.3f}, held back {held_loss:.3f}, right {((guess > 0) == (done[held_rows] > 0)).mean():.1%}, "
              f"{time.monotonic() - begin:.0f} s", flush=True)
    print(score_table({"held back": (predict(model.load(args.name), states, held_rows), [clips.facts[i] for i in held_rows])}))
