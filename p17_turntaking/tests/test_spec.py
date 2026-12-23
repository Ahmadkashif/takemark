"""The spec's thresholds, against saved results. A miss is marked xfail with its reason, never tuned away."""
from __future__ import annotations

import json

import numpy as np
import pytest

from p17_turntaking import RESULT_DIR
from p17_turntaking.run_turns import NOISES, TUNED_VOICE


def saved(name: str):
    path = RESULT_DIR / name
    if not path.exists():
        pytest.skip(f"{name} is not made yet")
    text = path.read_text()
    return [json.loads(line) for line in text.splitlines()] if name.endswith("l") else json.loads(text)


def cut_ins(arm: str, name: str = "turns_pauses.json") -> int:
    return sum(r["cut_in"] for r in saved(name)[arm])


def p95(kind: str, condition: str) -> float:
    return float(np.percentile([r["reply_ms"] for r in saved("transport.jsonl") if r["kind"] == kind and r["condition"] == condition and r["answered"]], 95))


def test_marks_stay_within_two_frames_in_the_middle_of_every_line():
    rows = [r for r in saved("marks_test.jsonl") if "error_ms" in r]
    for name in {r["condition"] for r in rows}:
        assert np.median([abs(r["error_ms"]["audio time"]) for r in rows if r["condition"] == name]) <= 40


def test_webrtc_p95_rises_by_at_most_a_fifth_at_two_percent_loss():
    assert p95("WebRTC", "loss 2%") <= 1.2 * p95("WebRTC", "clean")


@pytest.mark.xfail(strict=True, reason="nearby, a lost packet is sent again within milliseconds. The WebSocket gets worse only with loss and distance together")
def test_websocket_p95_visibly_degrades_at_two_percent_loss():
    assert p95("WebSocket", "loss 2%") >= 1.2 * p95("WebSocket", "clean")


def test_websocket_p95_degrades_with_loss_and_distance():
    assert p95("WebSocket", "loss 2%, RTT +150 ms") >= 1.2 * p95("WebSocket", "RTT +150 ms")


@pytest.mark.xfail(strict=True, reason="every model runs on 8 shared CPU cores. The spec's 900 ms is for cloud services on a fast link")
def test_whole_agent_answers_in_900_ms():
    waits = [t["wait_ms"] for r in saved("agent.jsonl") if r["kind"] == "WebRTC" and r["condition"] == "clean" for t in r["turns"]]
    assert np.median(waits) <= 900


def test_a_300_ms_timer_cuts_in_on_half_the_pauses():
    assert cut_ins("vad300") >= 15


@pytest.mark.xfail(strict=True, reason="28 of 30 on halves spoken apart, 20 of 30 on sentences spoken in one go. It hears synthetic phrase ends as finished")
def test_our_model_cuts_in_on_at_most_one_pause_in_ten():
    assert cut_ins("ours") <= 3


def test_hums_stop_it_at_most_twice_in_ten():
    rows = [r for r in saved("turns_backchannel.json") if r["kind"] == "hum" and r["voice"] != TUNED_VOICE]
    assert len(rows) == 10 and sum(r["stops"] for r in rows) <= 2


@pytest.mark.xfail(strict=True, reason="3 of 10 coughs stop it: they last too long, or Whisper hears a word in them")
def test_noises_stop_it_at_most_twice_in_ten():
    rows = saved("turns_backchannel.json")
    assert all(sum(r["stops"] for r in rows if r["kind"] == noise) <= 2 for noise in NOISES)


def test_every_real_interruption_is_quiet_within_300_ms():
    rows = [r for r in saved("turns_backchannel.json") if r["kind"] == "floor"]
    assert all(r["stops"] and r["quiet_after_s"] <= 0.3 for r in rows)
