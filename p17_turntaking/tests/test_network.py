"""The network parts, without any model."""
from __future__ import annotations

import asyncio
import math

import numpy as np
import pytest

from p17_turntaking import LOOPBACK, NET_FRAME, NET_RATE_HZ, PACKAGE_DIR
from p17_turntaking.marks import SLATE_AT_S, TAKE_AT_S, Inbox, Mark, error_ms, inside_word, pack, positions, slate
from p17_turntaking.net.jitter import WRAP, Player, unwrap
from p17_turntaking.net.relay import Fate, Relay, Weather, is_media


def fates(weather: Weather, count: int = 20_000, seed: int = 3) -> list:
    fate = Fate(weather, seed)
    return [fate.next() for _ in range(count)]


@pytest.mark.parametrize("loss", [0.02, 0.05])
@pytest.mark.parametrize("burst", [1.0, 3.0])
def test_relay_loses_the_share_it_was_asked_to(loss, burst):
    lost = np.array([f is None for f in fates(Weather(loss=loss, burst=burst))])
    assert abs(lost.mean() - loss) < 0.01
    runs = np.diff(np.flatnonzero(np.diff(np.concatenate([[0], lost.astype(int), [0]]))))[::2]
    assert abs(runs.mean() - max(burst, 1 / (1 - loss))) < 0.35


def test_same_seed_same_weather():
    weather = Weather(loss=0.05, jitter_ms=50)
    assert fates(weather, 500) == fates(weather, 500)
    assert fates(weather, 500) != fates(weather, 500, seed=4)


def test_delay_is_half_the_round_trip_and_jitter_is_centred():
    delays = [f for f in fates(Weather(rtt_ms=150, jitter_ms=50))]
    assert 75 <= min(delays) < 77 and 173 < max(delays) <= 175
    assert abs(np.mean(delays) - 125) < 1


def test_rtp_time_wraps():
    assert unwrap(5, WRAP - 10) == WRAP + 5
    assert unwrap(WRAP - 5, WRAP + 10) == WRAP - 5
    assert unwrap(1000, 900) == 1000


class FakeEars:
    def decode(self, payload: bytes) -> np.ndarray:
        return np.full(NET_FRAME, float(payload[0]), dtype=np.float32)


def played(order: list[int], skip_lost: bool = False, count: int = 6) -> list[float]:
    player = Player(skip_lost=skip_lost)
    player.ears = FakeEars()
    for n in order:
        player.push(n * NET_FRAME, bytes([n]))
    return [float(player._take()[1][0]) for _ in range(count)]


def test_player_sorts_and_fills():
    assert played([1, 3, 2, 4, 5, 6]) == [1, 2, 3, 4, 5, 6]
    filled = played([1, 2, 4, 5, 6])
    assert filled[2] == pytest.approx(2 * 0.6) and filled[3:] == [4, 5, 6]


def test_the_skip_fault_shortens_the_sound():
    assert played([1, 2, 4, 5, 6], skip_lost=True, count=5) == [1, 2, 4, 5, 6]


def test_a_late_packet_is_counted_not_played():
    player = Player()
    player.ears = FakeEars()
    player.push(NET_FRAME, b"\1")
    player._take(), player._take()
    player.push(2 * NET_FRAME, b"\2")
    assert player.counts["late"] == 1 and not player.waiting


def example() -> Mark:
    zero = WRAP - 30_000                # the clock wraps inside the take
    return Mark("m1", "retake", (zero + 3.6 * NET_RATE_HZ) % WRAP, zero, zero + 5 * NET_FRAME, 100.0 + 3.8)


def test_three_stamps():
    truth = {"sample": 2 * 16_000, "end_sample": 2 * 16_000 + 8000}
    got = positions(example(), arrived_s=54.0, narrator_started_s=50.0)
    assert error_ms(got["audio time"], truth) == pytest.approx(0, abs=0.1)
    assert error_ms(got["arrival"], truth) == pytest.approx(400)
    assert inside_word(got["audio time"], truth) and not inside_word(got["arrival"] + 0.2, truth)
    assert error_ms(positions(example(), 54.0, 50.0, count_from_first=True)["audio time"], truth) == pytest.approx(-100, abs=0.1)


def test_doubles_are_dropped():
    inbox = Inbox()
    assert [inbox.receive(pack(example()), t) for t in (1.0, 2.0, 3.0)] == [True, False, False]
    assert inbox.marks["m1"][1] == 1.0 and inbox.copies == 3


def test_director_finds_words_and_slates_by_sound_alone():
    from p17_turntaking.director import MATCH, SLATE_MATCH, search

    random = np.random.default_rng(5)
    word = np.convolve(random.normal(size=6400 + 8), np.ones(8) / 8, "valid")[:6400].astype(np.float32)
    sound = random.normal(0, 0.02, 48_000).astype(np.float32)
    sound[21_000:21_000 + 6400 * 3] += np.interp(np.arange(6400 * 3) / 3, np.arange(6400), word)
    sound[3000:3000 + int(0.12 * 48_000)] += slate(1, 48_000)
    found = search(sound, {"word": word, 0: slate(0, 16_000), 1: slate(1, 16_000)})
    assert abs(found["word"][0] - 7000) <= 1 and found["word"][1] > MATCH
    assert abs(found[1][0] - 1000) <= 1 and found[1][1] > SLATE_MATCH > found[0][1]


def test_everything_stays_on_this_machine():
    """Two connected peers and the relay: no socket on any other address, and no STUN server."""
    from p17_turntaking.net.loopback import open_addresses
    from p17_turntaking.net.rtc import Pair, Tap

    async def run():
        relay = await Relay(Weather(), 1).open()
        got, pair = [], None
        pair = Pair(np.zeros(NET_RATE_HZ, dtype=np.float32), relay, Player(), got.append)
        await pair.connect()
        addresses = open_addresses()
        servers = [c._RTCPeerConnection__configuration.iceServers for c in (pair.narrator, pair.director)]
        gathered = [t.receiver.transport.transport.iceGatherer._connection.stun_server for c in (pair.narrator, pair.director) for t in c.getTransceivers()]
        pair.channel.send("hello")
        pair.microphone.go.set()
        await asyncio.sleep(0.5)
        assert isinstance(pair.director.getReceivers()[0]._RTCRtpReceiver__jitter_buffer, Tap)
        packets = len(pair.player.waiting)
        await pair.close()
        return addresses, servers, gathered, got, packets

    addresses, servers, gathered, got, packets = asyncio.run(run())
    assert addresses == {LOOPBACK}
    assert servers == [[], []] and set(gathered) == {None}
    assert got == ["hello"] and packets > 10


def test_no_page_and_no_module_opens_a_microphone_or_a_public_server():
    for path in [*PACKAGE_DIR.rglob("*.py"), *PACKAGE_DIR.rglob("*.html"), *PACKAGE_DIR.rglob("*.js")]:
        if "tests" in path.parts:
            continue
        text = path.read_text()
        for word in ("getUserMedia", "sounddevice", "arecord", "0.0.0.0", "\"stun:", "\"turn:", "SoundCard"):
            assert word not in text, f"{path.name}: {word}"


def test_media_is_told_from_the_rest():
    assert is_media(bytes([0x80, 96]) + bytes(20)) and not is_media(bytes([0x80, 200]) + bytes(20))
    assert not is_media(bytes([0x16]) + bytes(20)) and not is_media(bytes([0x00]) + bytes(20))


def test_slates_do_not_overlap_the_take():
    assert SLATE_AT_S[-1] + 0.12 < TAKE_AT_S and math.isclose(len(slate(0, 48_000)) / 48_000, 0.12)


def mark_row(take: str, steady: bool, error: float, n: int, number: int = 1) -> dict:
    stamps = ("audio time", "wall clock", "arrival")
    return {"condition": "clean", "seed": 1, "take": take, "mark": f"{take}-{number}", "fate": "landed", "match": 0.9, "delivery_ms": 5.0,
            "call": {"steady": steady, "played": n}, "error_ms": dict.fromkeys(stamps, error), "inside": dict.fromkeys(stamps, True)}


TRIED = [mark_row("a", False, 500.0, 1), mark_row("a", False, 400.0, 1, number=2), mark_row("b", True, 2.0, 2),
         mark_row("a", True, 1.0, 3), mark_row("a", True, 1.5, 3, number=2)]        # take a stalled, then was run again


def test_the_headline_takes_first_tries_whatever_their_stalls():
    from p17_turntaking.report import pick

    assert [r["error_ms"]["arrival"] for r in pick(TRIED, steady_only=False)] == [500.0, 400.0, 2.0]
    assert [r["error_ms"]["arrival"] for r in pick(TRIED, steady_only=True)] == [2.0, 1.0, 1.5]


def test_no_call_is_run_a_second_time():
    from p17_turntaking.run_marks import STALL_MS, still_to_run

    takes = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    assert STALL_MS == 40
    assert still_to_run(TRIED[:1], ["clean"], [1], takes) == [("clean", 1, {"id": "b"}), ("clean", 1, {"id": "c"})]
    assert still_to_run(TRIED, ["clean"], [1, 2], takes)[0] == ("clean", 1, {"id": "c"})


def test_the_table_shows_both_rows_and_counts_calls():
    from p17_turntaking.report import marks_table

    lines = marks_table(TRIED).splitlines()
    assert "first try, 2" in lines[2] and "500.0" in lines[2]
    assert "steady, 2" in lines[5] and " 2.0" in lines[5] and "500" not in lines[5]
    assert "1 of 2" in lines[-1] and "1 of 3" in lines[-1]


def test_marks_are_sent_without_a_second_try_by_the_network():
    from p17_turntaking.net.rtc import Pair

    async def run():
        relay = await Relay(Weather(), 1).open()
        sound = np.zeros(NET_FRAME, dtype=np.float32)
        plain, sure = Pair(sound, relay, Player(), print), Pair(sound, relay, Player(), print, reliable=True)
        settings = [(p.channel.ordered, p.channel.maxRetransmits) for p in (plain, sure)]
        await plain.close()
        await asyncio.gather(sure.narrator.close(), sure.director.close())
        return settings

    assert asyncio.run(run()) == [(False, 0), (True, None)]
