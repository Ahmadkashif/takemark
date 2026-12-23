"""Who has the floor? The rules, without any model."""
import asyncio

import pytest

from p16_agent.stages import SpeechEvent
from p17_turntaking.line import HoldLine
from p17_turntaking.turns.ears import HoldEars, is_backchannel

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


@pytest.mark.parametrize("text", ["Mm-hmm.", "Okay.", "Yeah, right.", "Uh-huh", "", "[BLANK_AUDIO]", "(coughs)"])
def test_listening_words_are_not_interruptions(text):
    assert is_backchannel(text)


@pytest.mark.parametrize("text", ["Wait.", "Stop", "No.", "Okay, but wait", "Yeah, no"])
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
    assert seen[1][0] * 0.02 == pytest.approx(0.1 + 0.6, abs=0.03)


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
