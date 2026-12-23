"""`agent`: P16's whole voice agent, with a network between it and its caller.

What it is: the same models, the same scripted calls. Only the line and the
ears are swapped. We time from the caller's last sample to the answer's first
sound in the caller's ear, on the caller's side of the network.
Why it exists in a voice agent: a transport is judged by what the caller
hears. The agent's own log can't see the last leg.
"""
from __future__ import annotations

import asyncio
import json
import subprocess

import numpy as np

from p17_turntaking import REPO_DIR, RESULT_DIR
from p17_turntaking.net.links import LINKS
from p17_turntaking.net.relay import CONDITIONS

EARS = ("p16", "hold", "ours")          # P16's own; hold first; hold first plus our end-of-turn model
FEW_CONDITIONS = ("clean", "loss 2%")
PATH = RESULT_DIR / "agent.jsonl"


def p16_commit() -> str:
    return subprocess.run(["git", "-C", str(REPO_DIR.parent / "p16-lockline"), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()


# [S31] Two parts of P16 are swapped, the line and the ears. The agent itself is imported and not changed.
async def net_call(call: dict, models, kind: str, condition: str, seed: int, ears: str, name: str, interrupt_after_s: float | None) -> dict:
    from p16_agent.agent import Agent, State
    from p16_agent.caller import ScriptedCaller
    from p16_agent.ears import TurnEars
    from p16_agent.lockout import LockoutDialogue
    from p17_turntaking.line import NetLine
    from p17_turntaking.turns.ears import HoldEars
    from p17_turntaking.turns.short_words import ShortWords
    from p17_turntaking.turns.mind import make_ears

    link = await LINKS[kind](CONDITIONS[condition], seed).open()
    line, asked = NetLine(link), []
    caller = ScriptedCaller(call, line, interrupt_after_s, over_sound=True)

    def tell(event, data) -> None:
        caller.on_event(event, data)
        if event == "speaking":
            asked.append((data, line.asked_until))

    inner = make_ears("ours", name) if ears == "ours" else TurnEars()
    agent = Agent(line, inner, models.stt, models.brain, models.voice, LockoutDialogue(call["hour"]), on_event=tell)
    agent.caller_stopped_at = lambda: caller.stopped_at
    if ears != "p16":
        agent.ears = HoldEars(inner, line, lambda: agent.state is State.SPEAKING and agent.reply is not None, ShortWords(models.stt).transcribe)
    talking = asyncio.create_task(caller.run(), name="caller")
    try:
        await agent.run(models.greeting)
    finally:
        talking.cancel()
        await asyncio.gather(talking, return_exceptions=True)
        await link.close()
    waits = [(step, at, line.heard_after(at)) for step, at in asked]
    row = {"kind": kind, "condition": condition, "ears": ears, "call": call["id"], "seed": seed, "p16": p16_commit(), "finished": caller.events.empty() and len(agent.turns) > 0,
           "turns": [{"step": step, "wait_ms": round(1000 * (heard - at), 1)} for step, at, heard in waits if heard],
           "unheard": sum(heard is None for *_, heard in waits), "frames_dropped": line.lost, "clock_late_ms": round(max(link.a.worst_ms, link.b.worst_ms), 1)}
    if caller.interruptions and agent.barge_ins:
        began = caller.interruptions[0]
        first = next((b for b in agent.barge_ins if b["last_sound"] and b["noticed"] > began), None)
        if first:
            after = [t for t in line.ear_sounds if t < first["noticed"] + 1.0]      # the next answer takes longer than a second
            row["quiet_ms"] = {"agent": round(1000 * (first["last_sound"] - began), 1), "caller's ear": round(1000 * (after[-1] + 0.02 - began), 1) if after else None}
    return row


def table(rows: list[dict]) -> str:
    lines = [f"{'condition':<12}{'transport':<12}{'ears':<8}{'calls':>6}{'answers':>9}{'wait p50':>11}{'p95':>9}{'worst':>9}{'clock late over 40 ms':>24}"]
    for key in dict.fromkeys((r["condition"], r["kind"], r["ears"]) for r in rows):
        some = [r for r in rows if (r["condition"], r["kind"], r["ears"]) == key]
        waits = [t["wait_ms"] / 1000 for r in some for t in r["turns"]]
        lines.append(f"{key[0]:<12}{key[1]:<12}{key[2]:<8}{len(some):>6}{len(waits):>9}" + (f"{np.median(waits):>9.2f} s{np.quantile(waits, 0.95):>7.2f} s{max(waits):>7.2f} s" if waits else " " * 29)
                     + f"{sum(r['clock_late_ms'] > 40 for r in some):>17} calls")
    quiet = [(r["kind"], r["condition"], r["quiet_ms"]) for r in rows if "quiet_ms" in r]
    lines += [f"interrupted, {kind}, {condition}: quiet after {q['agent']:.0f} ms at the agent, {q['caller' + chr(39) + 's ear']:.0f} ms in the caller's ear" for kind, condition, q in quiet if q["caller's ear"]]
    return "\n".join(lines) + "\nwait: the caller's last sample to the answer's first sound in the caller's ear. WebSocket loss is modelled, without congestion control."


def run_agent(args) -> None:
    from p16_agent.caller import load_calls, prepare
    from p16_agent.session import Config, Models

    rows = [json.loads(line) for line in PATH.read_text().splitlines()] if PATH.exists() else []
    if not args.show:
        calls = load_calls("test")[:args.calls]
        prepare(calls)
        models = Models(Config())
        have = {(r["condition"], r["kind"], r["ears"], r["call"], r["seed"]) for r in rows}
        for k, call in enumerate(calls):                # one call in every cell, then the next call, so load is spread
            for condition in args.condition:
                for kind in args.kind:
                    for ears in args.ears:
                        if (condition, kind, ears, call["id"], args.seed) in have:
                            continue
                        row = asyncio.run(net_call(call, models, kind, condition, args.seed, ears, args.name, 1.0 if k % 2 else None))
                        rows.append(row)
                        with PATH.open("a") as out:
                            out.write(json.dumps(row) + "\n")
                        print(f"{condition}, {kind}, {ears}, {call['id']}: {len(row['turns'])} answers", flush=True)
        models.close()
    print(table(rows))
