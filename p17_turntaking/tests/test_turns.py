"""Who has the floor? The rules, without any model."""
import asyncio

import numpy as np
import pytest

from p16_agent.stages import SpeechEvent
from p17_turntaking.line import HoldLine
from p17_turntaking.turns.ears import LONG_SPEECH_S, HoldEars, is_backchannel

FRAME = bytes(640)


class Script:
    """Stands in for P16's ears: gives set events at set frames."""

    def __init__(self, events):
        self.events, self.n = events, 0

    def push(self, frame):
        self.n += 1
        return [SpeechEvent(kind, at, self.n * 0.02) for n, kind, at in self.events if n == self.n]


def play(events, text="", talking=True, frames=80, think_frames=5):
    async def run():
        line, seen = HoldLine(), []

        async def transcribe(pcm):
            for _ in range(think_frames):
                await asyncio.sleep(0)
            return text
        ears = HoldEars(Script(events), line, lambda: talking, transcribe)
        for n in range(1, frames + 1):
            seen += [(n, e.kind) for e in ears.push(FRAME)]
            seen += [(n, "held")] if line.held and not any(k == "held" for _, k in seen) else []
            await asyncio.sleep(0)
        return seen, line, ears
    return asyncio.run(run())


HUM = [(10, "start", 0.1), (25, "pause", 0.3)]


@pytest.mark.parametrize("text", ["Mm-hmm.", "Okay.", "Yeah, right.", "Uh-huh", "", "[BLANK_AUDIO]", "(coughs)", "mmmhum", "in Mamham", "and memhums"])
def test_listening_words_are_not_interruptions(text):
    assert is_backchannel(text)


@pytest.mark.parametrize("text", ["Wait.", "Stop", "No.", "Okay, but wait", "Yeah, no", "Mm-hmm, no", "Mm-hmm, wait"])
def test_words_that_take_the_floor(text):
    assert not is_backchannel(text)


def test_a_hum_holds_the_sound_and_then_it_goes_on():
    seen, line, ears = play(HUM, "Mm-hmm.")
    assert seen == [(10, "held")]
    assert not line.held and ears.log[0]["what"] == "went on" and ears.log[0]["held_ms"] > 0


def test_a_short_wait_is_passed_on_with_its_end():
    seen, line, _ = play(HUM, "Wait.")
    assert [k for _, k in seen] == ["held", "start", "pause"] and not line.held


def test_long_speech_is_an_interruption_before_it_ends():
    seen, _, ears = play([(10, "start", 0.1)])
    assert [k for _, k in seen] == ["held", "start"] and ears.log[0]["why"] == "long"
    assert seen[1][0] * 0.02 == pytest.approx(0.1 + LONG_SPEECH_S + 0.2, abs=0.03)


def test_speaking_again_before_the_verdict_takes_the_floor():
    seen, _, _ = play([*HUM, (27, "start", 0.52)], "Mm-hmm.", think_frames=1000)
    assert [k for _, k in seen] == ["held", "start", "pause", "start"]


def test_when_the_agent_is_silent_nothing_is_held():
    seen, _, _ = play(HUM, "Okay.", talking=False)
    assert [k for _, k in seen] == ["start", "pause"]


def test_a_held_line_keeps_its_place():
    async def run():
        line = HoldLine()
        await line.play(b"\x01\x02" * 640)
        line.hold()
        assert line.take(0.0) == FRAME and len(line.waiting) == 2
        line.resume()
        assert line.take(0.0) != FRAME
    asyncio.run(run())


def mind(score, events):
    from p17_turntaking.turns.mind import MindEars

    class Detector:
        n = 0

        def push(self, audio):
            self.n += 1
            return [(kind, at) for n, kind, at in events if n == self.n]
    ears = MindEars(lambda sound: score, fallback_ms=1200, detector="ours")
    ears.detector = Detector()
    return ears, [(n, e.kind) for n in range(1, 100) for e in ears.push(FRAME)]


TALK = [(5, "speech_start", 0.06), (30, "speech_end", 0.4)]


def test_a_yes_ends_the_turn_in_the_same_frame():
    ears, seen = mind(1.0, TALK)
    assert seen == [(5, "start"), (30, "pause"), (30, "end")] and len(ears.asked) == 1


def test_a_no_waits_for_the_fallback_timer():
    ears, seen = mind(-1.0, TALK)
    assert seen[:2] == [(5, "start"), (30, "pause")]
    assert seen[2][1] == "end" and seen[2][0] == pytest.approx((0.4 + 1.2) / 0.02, abs=1)


def test_a_no_is_forgotten_when_they_go_on():
    _, seen = mind(-1.0, [*TALK, (50, "speech_start", 0.98)])
    assert (50, "start") in seen and not any(kind == "end" for _, kind in seen)


def test_the_30_sentences_each_have_one_pause_and_no_real_number():
    from p17_turntaking.run_turns import PAUSE_SENTENCES

    assert len(set(PAUSE_SENTENCES)) == 30 and all(s.count("|") == 1 for s in PAUSE_SENTENCES)
    assert all("zero one" in s for s in PAUSE_SENTENCES if "five five five" in s)


def test_pages_are_served_on_this_machine_only_and_a_click_comes_back():
    import json

    from websockets.asyncio.client import connect
    from websockets.exceptions import InvalidStatus

    from p17_turntaking.web.server import Tabs

    async def go():
        tabs, clicks = Tabs(), []
        tabs.on_click = clicks.append
        server = await tabs.serve(8719)
        assert [s.getsockname()[0] for s in server.sockets] == ["127.0.0.1"]
        reader, writer = await asyncio.open_connection("127.0.0.1", 8719)
        writer.write(b"GET /director HTTP/1.1\r\nHost: 127.0.0.1:8719\r\n\r\n")
        head = (await reader.readline()).decode()
        writer.close()
        tabs.tell("scene", net="clean", title="")
        async with connect("ws://127.0.0.1:8719/ws/director", origin="http://127.0.0.1:8719", proxy=None) as tab:
            first = json.loads(await tab.recv())
            await tab.send(json.dumps({"kind": "click", "rtp": 960}))
            await asyncio.sleep(0.05)
        with pytest.raises(InvalidStatus):              # another site's page can't listen in
            await connect("ws://127.0.0.1:8719/ws/director", origin="http://example.com", proxy=None)
        server.close()
        return head, first["kind"], clicks
    head, kind, clicks = asyncio.run(go())
    assert "200" in head and kind == "scene" and clicks == [960.0]


def test_the_tabs_never_open_a_microphone_or_their_own_webrtc():
    from p17_turntaking.web.server import HERE

    code = "".join(p.read_text() for p in [*HERE.glob("*.html"), *HERE.glob("*.js")])
    assert not any(word in code for word in ("getUserMedia", "mediaDevices", "RTCPeerConnection", "https://"))


def test_the_voice_heard_in_tuning_is_in_no_headline_row():
    from p17_turntaking.run_turns import TUNED_VOICE, overlap_table

    row = lambda kind, voice, stops: {"id": f"{kind}-Uh-huh.-{voice}", "kind": kind, "voice": voice, "vad_stops": True, "stops": stops, "quiet_after_s": 0.1, "holds": []}
    text = overlap_table([row("hum", TUNED_VOICE, True), row("hum", "af_bella", False), row("floor", "af_bella", True), row("floor", TUNED_VOICE, True)]).splitlines()
    assert text[1].split()[:4] == ["hum", "1", "1", "0"]
    assert any(line.startswith("hum, voice used in tuning") and line.split()[-4:-1] == ["1", "1", "1"] for line in text)


def test_the_demo_says_why_a_hum_stopped_it():
    from p17_turntaking.demo import why_stopped
    from p17_turntaking.playback import how_quiet

    assert "too slow" in why_stopped([{"what": "went on", "why": "Mm-hmm."}, {"what": "stopped", "why": "no verdict in time"}])
    assert "Uh-huh." in why_stopped([{"what": "stopped", "why": "Uh-huh."}])
    assert how_quiet(240).startswith("quiet 240 ms") and "pause" in how_quiet(-684)


def test_a_sentence_spoken_in_one_go_is_cut_at_the_second_part(monkeypatch):
    from types import SimpleNamespace

    from p17_turntaking import run_turns

    sound = np.arange(32000, dtype=np.float32)
    asked = {}

    def words(heard, text):
        asked["text"] = text
        return [SimpleNamespace(start_s=0.25 * i) for i in range(len(text.split()))]
    monkeypatch.setattr(run_turns, "spoken", lambda text, voice: sound)
    monkeypatch.setattr(run_turns, "_aligner", lambda: SimpleNamespace(words=words))
    first, rest = run_turns.split_flow("My number is,", "five five.", "any")
    assert asked["text"] == "my number is five five"
    assert len(first) == round(0.75 * 16000) and np.array_equal(np.concatenate([first, rest]), sound)
