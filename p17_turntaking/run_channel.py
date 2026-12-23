"""`channel`: what does the data channel promise, and what does it keep?

What it is: the same small message, hundreds of times, in three ways: sent
once with no second try, sent three times with no second try, and sent once on
a channel that resends until it arrives.
Why it exists in a voice agent: "reliable" is not free. A lost message that is
sent again arrives late, and the wait is set by a timer, not by you.
"""
from __future__ import annotations

import asyncio
import json
import time

import numpy as np

from p17_turntaking import NET_RATE_HZ, RESULT_DIR
from p17_turntaking.marks import REPEAT_GAP_MS
from p17_turntaking.net.jitter import Player
from p17_turntaking.net.relay import CONDITIONS, Relay

MODES = {"sent once": (1, False), "sent 3 times": (3, False), "resent until it arrives": (1, True)}
GAP_MS = 250                            # between messages, far apart as marks are, so none pushes the next along
WAIT_S = 8.0                            # after the last message, for late ones


# [S15] Same message, same weather, three promises.
async def trial(name: str, mode: str, count: int, seed: int) -> dict:
    from p17_turntaking.net.rtc import Pair

    copies, reliable = MODES[mode]
    relay, sent, got = await Relay(CONDITIONS[name], seed).open(), {}, {}
    pair = Pair(np.zeros(NET_RATE_HZ, dtype=np.float32), relay, Player(), lambda text: got.setdefault(int(text), time.monotonic()), reliable=reliable)
    await pair.connect()
    relay.start_weather()
    loop = asyncio.get_running_loop()
    for n in range(count):
        sent[n] = time.monotonic()
        for k in range(copies):
            loop.call_later(k * REPEAT_GAP_MS / 1000, pair.channel.send, str(n))
        await asyncio.sleep(GAP_MS / 1000)
    await asyncio.sleep(WAIT_S)
    settings = {"ordered": pair.channel.ordered, "maxRetransmits": pair.channel.maxRetransmits, "maxPacketLifeTime": pair.channel.maxPacketLifeTime}
    await pair.close()
    waits = [(got[n] - sent[n]) * 1000 for n in sent if n in got]
    return {"condition": name, "mode": mode, "sent": count, "never_arrived": count - len(waits), "p50_ms": round(float(np.median(waits)), 1),
            "p95_ms": round(float(np.percentile(waits, 95)), 1), "p99_ms": round(float(np.percentile(waits, 99)), 1), "worst_ms": round(max(waits), 1), "settings": settings}


async def every(args) -> list[dict]:
    names = args.condition or ["loss 2%", "loss 5%", "loss 2%, RTT +150 ms"]
    return await asyncio.gather(*(trial(name, mode, args.messages, args.seed * 100 + i) for i, name in enumerate(names) for mode in MODES))


def run_channel(args) -> None:
    rows = asyncio.run(every(args))
    (RESULT_DIR / "channel.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(f"{'condition':<22}{'mode':<25}{'sent':>5}{'never':>7}{'p50':>8}{'p95':>8}{'p99':>8}{'worst':>8} ms   settings")
    for r in rows:
        s = r["settings"]
        print(f"{r['condition']:<22}{r['mode']:<25}{r['sent']:>5}{r['never_arrived']:>7}{r['p50_ms']:>8.0f}{r['p95_ms']:>8.0f}{r['p99_ms']:>8.0f}{r['worst_ms']:>8.0f}      "
              f"ordered={s['ordered']} maxRetransmits={s['maxRetransmits']}")
