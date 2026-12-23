"""`align`: mark the aligner right or wrong, then write the answer keys."""
from __future__ import annotations

import json

import numpy as np

from p17_turntaking import RESULT_DIR, shown
from p17_turntaking.align import SURE, Aligner, check_digits, check_openings
from p17_turntaking.script import SCRIPT_FILE, SPLITS, build, freeze, load


def summary(errors: np.ndarray) -> dict:
    size = np.abs(errors)
    return {"words": len(errors), "median_ms": round(float(np.median(errors)), 1), "median_abs_ms": round(float(np.median(size)), 1),
            "p95_abs_ms": round(float(np.percentile(size, 95)), 1), "worst_ms": round(float(size.max()), 1), "within_50_ms": round(float((size <= 50).mean()), 3)}


def line(name: str, s: dict) -> str:
    return f"  {name:<46}{s['words']:>5}{s['median_ms']:>9.0f}{s['median_abs_ms']:>9.0f}{s['p95_abs_ms']:>8.0f}{s['worst_ms']:>8.0f}{100 * s['within_50_ms']:>8.0f}%"


def run_align(args) -> None:
    aligner = None
    if args.check:
        aligner = Aligner()
        sure = lambda rows: rows[rows[:, 1] >= SURE][:, 0]
        plain, dip = check_digits(aligner, dip=False)["test"], check_digits(aligner)["test"]
        any_clip, opening = check_digits(aligner, any_clip=True)["test"], check_openings(aligner)
        table = {"joined digits, first letter only": summary(sure(plain)), "joined digits, dip rule (used)": summary(sure(dip)),
                 "  the same, doubtful words kept": summary(dip[:, 0]), "  the same, noisy clips too (key itself is off)": summary(any_clip[:, 0]),
                 "audiobook, first word against first sound": summary(sure(opening))}
        print("How far is a word's start from where we know it is? ms\n")
        print(f"  {'':<46}{'words':>5}{'median':>9}{'|median|':>9}{'|p95|':>8}{'worst':>8}{'<=50 ms':>9}")
        print("\n".join(line(k, v) for k, v in table.items()))
        (RESULT_DIR / "aligner.json").write_text(json.dumps(table, indent=1) + "\n")
    for split in SPLITS if args.split == "all" else [args.split]:
        written = SCRIPT_FILE.exists() and split in json.loads(SCRIPT_FILE.read_text())
        if not written:
            aligner = aligner or Aligner()
            freeze(split, build(split, aligner))
        key, takes = load(split)
        print(f"\n{split}: {len(takes)} takes, {sum(len(t['marks']) for t in takes)} marks, {sum(t['seconds'] for t in takes):.0f} s, key {key} in {shown(SCRIPT_FILE)}")
        for take in takes if args.show else []:
            print(f"  {take['id']} reader {take['reader']}: " + "; ".join(f"{m['sample'] / 16000:.2f} s {m['note']}" for m in take["marks"]))
