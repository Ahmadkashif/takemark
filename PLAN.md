# PLAN: P17 Turn-taking Over the Network (Takemark)

Status: waiting for approval. No build code exists yet and nothing has been installed. "Checked" means looked up, read in the source or tried on 23 Dec 2026. All other sizes and times are estimates.

## a. Scope

**From the customer brief (wins over the spec)**

- A data channel beside the audio carries the director's take marks, such as "retake from 'the river'".
- Headline: **alignment error in ms** between a mark and its word at 0, 2 and 5% packet loss and at 150 ms extra round trip.
- The director's barge-in uses the same interruption path as the agent (P16's `Agent._barge_in`).
- Demo: two browser tabs, narrator and director. Marks land on the narrator's waveform at the right word.

**From the spec**

- Part A: a WebSocket transport, a WebRTC transport, the same reply-time table for both, and an impairment report.
- Part B: our own end-of-turn model (audio, text, fusion), int8 ONNX export, a comparison with Smart Turn v3.2 and with silence timers, and an A/B inside the agent.

### What "alignment error" means

- **The truth.** Every narrator clip is a LibriSpeech reading. Our CTC forced aligner gives the start of each word, as a sample number in the clip. A seeded script picks the words to mark. Both are saved and hashed before any impaired run.
- **The director.** A scripted director hears the audio that came through the network. It clicks when the marked word starts *in what it hears*. It finds that moment by matching the sound it is playing against the clean clip. It never reads a time stamp to do that. Otherwise the test would check the stamps against themselves.
- **The error.** `mark position on the narrator's timeline - true start of the word`, in ms, with its sign. We report the median, p95 and worst of the absolute error, the signed median, and the share of marks inside the right word.
- **Human reaction time is left out.** A person clicks a few hundred ms late. That is the same with or without a network. `--reaction-ms` adds it.
- **A mark whose packet is lost.** It has no position, so it has no error in ms. It counts as **a miss** in every "share of marks" figure, and the number lost stands next to the ms figure. A mark that arrives late keeps its error, and its delivery time goes in a separate column. Nothing is dropped quietly.
- **A word that was lost.** If the marked word itself was destroyed by packet loss, the director may not find it. That is "word not heard". It is counted and shown apart from lost marks.

### Three ways to stamp a mark, all from the same runs

| Stamp | How it works | What should go wrong (a guess, to be tested) |
|---|---|---|
| Arrival | The mark is pinned to what the narrator is saying when it arrives | Off by the full round trip plus buffering. Far worse with 150 ms extra |
| Wall clock | The mark carries the director's clock time. The clocks are assumed equal | Off by the one-way trip plus buffering, and by any clock difference |
| **Audio time** | The mark carries the RTP time of the sound in the director's ear | Only rounding error should be left, at any loss or delay |

Arrival is the baseline that the headline must beat.

**Tying RTP time to the clip.** RTP time starts at a random number, so both sides need one shared point. The narrator plays a short *slate* sound before the reading, as on a film set. The director's side notes the RTP time at which it heard it. Counting from the first packet instead is wrong when the first packet is lost. That is one of the faults.

**Out of scope, and why**

| Item | Reason |
|---|---|
| LiveKit Cloud, Daily, Deepgram, Cartesia, Groq | Local only: no cloud accounts |
| Pipecat, LiveKit Agents | Checked: Pipecat would replace `protobuf` and `soundfile`, LiveKit Agents would replace `opentelemetry-api` |
| LiveKit's turn-detector model | Checked: its own licence, not an open one |
| `livekit/eot-evals` | Checked: the address asks for a login. LiveKit's open `eot-bench-data` replaces it |
| STUN and TURN servers | Local only. The deck explains them with a drawing of this build's own path |
| 1 to 5 listening scores | They need a person. Owner follow-up in the README. We report the share of sound that was filled in |
| Real microphones | Never opened. Pages take their sound from a file, and a test checks that no page asks for a microphone |

## b. Files and modules

| File in `p17_turntaking/` | Role |
|---|---|
| `__main__.py`, `console.py` | CLI, thread cap, tables |
| `align.py` | CTC forced alignment: a Viterbi path over wav2vec2's letter scores |
| `script.py` | Clips, words to mark, seeds, the saved truth and its hash |
| `net/relay.py` | Our impairment relay for UDP: loss, delay, jitter, reordering, all seeded |
| `net/tcp_delay.py` | What one lost segment does to a TCP stream (a model, see j) |
| `net/loopback.py` | Keeps aiortc on 127.0.0.1 with no STUN server |
| `net/jitter.py` | Our jitter buffer and playout clock |
| `net/rtc.py` | Narrator and director peers over aiortc: Opus audio and a data channel |
| `net/ws.py` | The same two ends over a WebSocket |
| `marks.py` | The mark message, three stamps, repeats, duplicates removed by id |
| `director.py` | The scripted director: finds the word in the sound it hears |
| `line.py` | `NetLine`: a network behind P16's `AudioLine` interface |
| `turns/ears.py` | End-of-turn decision and the backchannel check, as a drop-in for P16's `TurnEars` |
| `eot/data.py`, `train_audio.py`, `train_text.py`, `fusion.py`, `export.py`, `evaluate.py` | Part B |
| `web/` | `server.py`, `narrator.html`, `director.html` |
| `measure.py`, `report.py`, `plots.py`, `faults.py`, `demo.py` | Runs, intervals, figures, faults, demo |
| `tests/`, `outputs/` | Tests; stdout, tables, plots |

**From P16, imported and not changed:** `Agent`, `Settings`, `Playback`, `SimLine`, `TurnEars`, `Models`, and the caller clips. P16 stays checked out on `build/p16`. `stages.py` there says P17 may swap the line and the ears, and that is all we swap. **From P3:** the YIN pitch tracker, for the pitch slope.

No earlier build has a forced aligner (checked), so `align.py` is new. It is about 40 lines plus the model.

## c. CLI

| Command | Main flags |
|---|---|
| `demo` | `--no-browser`, `--loss`, `--rtt-ms`, `--stamp`, `--no-play` |
| `serve` | `--port`, `--loss`, `--jitter-ms`, `--rtt-ms`, `--seed` |
| `fetch` | `--only`, `--list` |
| `align` | `--check`, `--clip` |
| `marks` | `--condition`, `--stamp`, `--repeats`, `--reaction-ms`, `--buffer-ms`, `--inject` |
| `transport` | `--kind ws\|rtc`, `--condition`, `--stock-buffer` |
| `agent` | `--kind`, `--ears`, `--condition` |
| `turns` | `--arm vad800\|vad300\|smartturn\|ours`, `--set pauses\|backchannel` |
| `eot train-audio`, `train-text`, `fuse`, `export`, `eval` | `--epochs`, `--minutes`, `--threads`, `--languages` |
| `reproduce` | `--check`, `--budget-s` |

**Faults (`--inject`)**

| Fault | What it does | How it shows |
|---|---|---|
| `count-from-first` | RTP time counted from the first packet that arrived | A constant error when the first packets are lost |
| `clock-drift` | The two clocks run at slightly different speeds | Wall-clock stamps slide, audio-time stamps don't |
| `drop-is-skip` | Lost frames are skipped, not filled | The sound shortens and the director hears words early |
| `one-shot-marks` | Marks are sent once and never repeated | Lost marks at 2 and 5% |
| `stock-buffer` | aiortc's own audio buffer | A gap of about 300 ms after one lost packet (expected) |
| `mm-hmm-stops` | P16's behaviour | Backchannels stop the agent |

## d. Data and downloads

All go to `data/p17_takemark/`. Sizes and licences are checked.

| Item | Size | Licence |
|---|---|---|
| Smart Turn v3.2 int8 ONNX | 9 MB | BSD-2-Clause |
| `smart-turn-data-v3.2-train`, 5 of 83 files | 2.49 GB | CC BY 4.0 |
| `smart-turn-data-v3.2-test`, 2 of 10 files | 0.98 GB | CC BY 4.0 |
| `livekit/eot-bench-data`, English | 0.59 GB | CC BY 4.0 |
| Whisper tiny, for its encoder | 0.15 GB | Apache-2.0 |
| SmolLM2-135M, for the text model | 0.27 GB | Apache-2.0 |
| **Total** | **4.49 GB** | under the 5 GB limit |

- The train and test files are shuffled (checked on four files). Each holds about 3,200 clips, a quarter of them English, split evenly between finished and unfinished. So five train files give about 3,900 English clips and 900 Spanish ones, and two test files give about 1,550 English.
- Each big file is deleted once its English and Spanish clips are taken out.
- `eot-bench-data` is real human speech with every pause labelled "hold" or "end of turn", and it has a cohort of short replies. It is the honest test, because most of Smart Turn's data is synthetic (82% in the files checked).
- **Already on disk, read only:** LibriSpeech test-clean and dev-clean (CC BY 4.0), wav2vec2-base-960h from P13's folder (Apache-2.0), P16's Whisper base.en, Qwen and Kokoro.
- **Marks:** 12 LibriSpeech test-clean readers, one stretch of about 20 s each, 5 marked words each: 60 marks. Settings are chosen on 4 dev-clean readers.
- **30 sentences with a pause in the middle:** written by hand, spoken by Kokoro voices, 555-01xx numbers only. Labelled synthetic.
- **Backchannel set:** 10 clips ("mm-hmm", "okay", "yeah", cough, keyboard), plus 10 short real interruptions ("wait", "stop", "no") and 10 long ones. ESC-50 coughs and typing are used for numbers only and never committed.
- Up to 3 short LibriSpeech clips may go in the deck, credited in `NOTICE.md`.

## e. Packages to install

**One: `aiortc==1.18.0` (BSD-3-Clause). I need your OK.** Output of `uv pip install --dry-run`:

```
Would download 9 packages
Would install 9 packages
 + aioice==0.15.1
 + aiortc==1.18.0
 + cryptography==51.0.1
 + dnspython==2.9.2
 + google-crc32c==1.9.1
 + ifaddr==0.2.0
 + pyee==16.1.1
 + pylibsrtp==1.2.0
 + pyopenssl==26.5.1
```

Nine new packages, no removals and no version changes. `av` 19.1.0 is installed already and fits (`av>=14,<20`).

I unpacked the two wheels and read them, without installing. Three things need handling:

1. **By default it uses Google's STUN server.** With no ICE server list, aiortc can fall back to `stun.l.google.com`. We always pass an empty list. A test fails if any STUN server is set.
2. **It skips 127.0.0.1** and offers the network card's address. `net/loopback.py` replaces that one function, so only 127.0.0.1 is offered. A test lists our open sockets and fails on any other address.
3. **Its audio buffer waits for lost packets.** After one lost packet it holds everything back until 16 packets have gone by, about 320 ms. We put our own jitter buffer in its place and measure both. That needs one private attribute, kept in one file, with a test that fails if a new version moves it.

**Fallback if you say no:** RTP-like packets of our own over plain UDP, with Opus from `av` and the same relay, jitter buffer and marks. The headline would still hold, but it would not be WebRTC, and the deck would say so.

Already installed: fastapi, uvicorn, websockets, onnxruntime, peft, transformers, silero-vad, scikit-learn, pyarrow, soxr.

## f. Tests

| Criterion | Test | Will it pass? |
|---|---|---|
| Brief: marks stay pinned to their words | p95 of audio-time error at or under 40 ms (two frames) in every condition | Expected |
| Brief: director's barge-in uses the agent's path | A director's interruption reaches `Agent._barge_in`, and the sound stops | Yes |
| Loopback only | Sockets of our processes are on 127.0.0.1; no STUN; no page asks for a microphone | Yes, subject to question 2 in j |
| Truth fixed first | The hash of the script matches the one stored with every run | Yes |
| [S/E] V2V p50 at most 900 ms, p95 at most 1.5 s, with cloud providers | None | **xfail.** P16 measured a p50 of 2.0 to 4.2 s on this CPU, and there is no cloud |
| [E] At 2% loss WebRTC p95 rises at most 20%, WebSocket visibly degrades | From the transport table | Unclear, reported either way |
| [E] Semantic arm cuts in on at most 1 of 10 pause sentences, VAD-0.3 s on at least 5 of 10 | On the 30 sentences: at most 3, at least 15 | Likely |
| [E] At most 2 of 10 false interruptions | Backchannel set | Likely for speech, unsure for cough and keyboard |
| [E] False interruptions fall by at least 50% against VAD only | Same 30 sentences | Likely |
| [S/E] Our audio model at least 90% on English v3.2 test | Our two test files | **Probably xfail.** 3,900 clips against 270,000 |
| [S/E] int8 under 50 ms per decision | One thread, busy cores, labelled | Unclear |
| [E] Fusion beats audio only on short replies | `eot-bench` short cohort, paired interval | Unclear, explained if not |
| Sanity anchor | Smart Turn v3.2 int8 on our test files: near its published 94.26% for English | Expected |

Unit tests need no model: relay statistics and seeds, jitter buffer with reordering and loss, mark duplicates, RTP wrap-around, aligner on made-up scores, `NetLine` with P16's fakes, hold and resume.

**Checking the aligner.** We join single spoken digits (Speech Commands, CC BY 4.0) at known sample positions and align them. That gives the aligner's own error in ms. It belongs beside the headline: "ms from the aligner's word start", not from a human's.

## g. The demo, minute by minute

`./vl -m p17_turntaking demo` starts a server on 127.0.0.1 and opens two tabs.

| Minute | What you see |
|---|---|
| 0:00 | Narrator tab: the waveform with its words. Director tab: the text and the sound, with a delay |
| 0:20 | The scripted director marks "retake from 'the river'" (the word depends on the clip). A flag lands on the word |
| 0:40 | Switch the stamp to "arrival": the flags land words later |
| 1:00 | 5% loss and 150 ms extra: arrival flags drift further, audio-time flags stay |
| 1:30 | The narrator's line plays back from the mark. The director speaks and it stops: the agent's own barge-in |
| 1:50 | "Mm-hmm" does not stop it. "Wait" does |
| 2:10 | The saved table, with lost marks counted |

You can click in the director tab yourself. `--no-browser` prints the same story in the terminal.

## h. Deck outline (about 28 slides)

1. A click in New York, a word in LA. 2. Demo. 3. Where it sits in a voice agent.
**Pin the mark:** 4. What alignment error means, and what a lost mark counts as. 5. Three clocks, one word (widget: drag delay and loss). 6. The slate. 7. The headline table. 8. How the truth was made, and its own error.
**The network:** 9. TCP waits, UDP doesn't (widget). 10. RTP, sequence and time. 11. Jitter buffer (widget: depth against gaps). 12. One lost packet, 320 ms of silence: the library's buffer and ours. 13. ICE, STUN, TURN, SFU, and this build's path. 14. Impairment table. 15. Marks sent once or three times.
**Whose turn is it?** 16. A pause is not an end. 17. Silence timer trade-off (widget). 18. The audio model. 19. Text model. 20. Fusion. 21. Trade-off curves with Smart Turn. 22. int8 and CPU time. 23. The A/B in the agent.
**Interruptions:** 24. P16's flaw, 8 of 8. 25. Hold first, decide next.
**Own it:** 26. Six mistakes. 27. Interview questions. 28. Quiz and plan.

## i. Compute

All runs use cores 0-7 at low priority. Measured today, on one thread with those cores 99% busy: the Whisper-tiny encoder on 8 s of sound takes 117 ms per clip forward and 312 ms per clip to train.

| Work | How | Time | Peak memory |
|---|---|---|---|
| Fetch and unpack | 1 process | network | 0.8 GB |
| Align 16 stretches and the digit check | 1 process | 5 min | 1.3 GB |
| Marks: 7 conditions × 3 seeds × 4 min | 1 process in real time, little CPU, resumable | 85 min | 0.5 GB |
| Transport: 7 conditions × 2 transports × 30 replies | 1 process in real time | 30 min | 0.5 GB |
| Audio features, first two layers | 1 process | 12 min | 1.1 GB |
| Audio model, last two layers and head | about 150 ms per clip, 5 epochs, stages under 20 min | 60 min | 1.5 GB |
| Transcripts for the text model (2,000 clips) | P16's Whisper base.en | 40 min | 0.8 GB |
| Text model, SmolLM2-135M with LoRA | stages under 20 min | 40 min | 1.8 GB |
| Whole agent over both transports | P16's three models in one process | 20 min | **2.5 GB** |
| Turn A/B, backchannels, int8 timing | 1 to 2 processes | 20 min | 2.5 GB |

- **Conditions:** 0%, 2% and 5% loss; 50 ms jitter; 150 ms extra round trip; 2% loss with 150 ms; 5% loss with 50 ms jitter and 150 ms.
- **Peak: 2.5 GB,** in one process. Under Amendment 3 a job starts only with its peak plus 3 GB available, so at most 5.5 GB. Never more than two compute processes.
- **Two reply-time tables, because P16's own time moves by seconds with load.** Transport delay is measured with a stand-in agent that answers after a fixed 300 ms. Then the whole agent runs at 0 and 2% loss only.
- Every timing says: 8 logical cores that share physical cores with other work.
- Late event-loop ticks are logged. Runs with a late tick are marked, not removed.

**Timing windows: 5, of up to 23 minutes.** Two for training, one for the transport table, one for the whole agent, one for int8 timing and the A/B. The marks runs need no window: they are one light process. I will ask before a sixth.

## j. Risks and open questions

**Questions for you**

1. **May I install aiortc 1.18.0?** Dry run in section e.
2. **How should the two tabs carry the sound?** I tried Chrome's own WebRTC on this machine today, with a generated tone and no microphone. It connects through 127.0.0.1 once the server rewrites the address. But Chrome opens its UDP sockets on **0.0.0.0**, and I found no switch that stops it. That breaks "everything binds 127.0.0.1".
   - **A, which I recommend:** WebRTC runs between two Python peers on 127.0.0.1, through the relay. Each tab is a screen for its peer over a local WebSocket. The headline and the demo use the same path, and the rule holds in full. The tabs then don't use WebRTC themselves, and the deck says so.
   - **B:** A, plus a separate check with WebRTC inside Chrome at 0 and 2% loss. It needs your exception for sockets on 0.0.0.0 while it runs. No outside server is used.
3. **Is the TCP loss model acceptable?** See the first risk.

**Risks**

- **TCP loss is a model, not the kernel.** A user-space relay sees a TCP stream, not its packets, so it can't drop one. `tcp_delay.py` holds a "lost" segment, and all that follow it, for as long as Linux would take to resend it: after three later segments plus a round trip, or 200 ms. It leaves out congestion control. So "WebSocket degrades under loss" is partly built in, and every table with it says **modelled**. Real `netem` is out: unprivileged namespaces are blocked here (checked), and Docker with NET_ADMIN would need an image and a kernel module loaded on your machine.
- **Random loss is kind.** Real networks lose packets in bursts. `--burst` adds a burst mode, shown as an extra row.
- **Both ends share one computer and one clock.** Wall-clock stamps look better than they would between two cities. The `clock-drift` fault shows the difference.
- **The scripted director is better than a person.** It has no reaction time and never picks the wrong word.
- **The aligner isn't a human.** It leans late or early by some ms. The network test is not affected, because the director listens for the same point. A claim about "the word" is.
- **Matching could fail on damaged audio.** Those marks are counted as "word not heard". If there are more than 1 in 20 at 5% loss, I report before changing the method.
- **A late mark is still useful, a lost one isn't.** aiortc waits at least a second before it resends a lost message (read in its source). So each mark is sent three times over 80 ms, and duplicates are dropped by id. `one-shot-marks` shows life without that.
- **Hold first, decide next.** When someone speaks over the agent, the sound pauses at once. If the speech ends within 0.6 s and is only a backchannel, the sound goes on. The price is a short gap at each "mm-hmm". We measure that gap, and that real interruptions still go quiet within 300 ms.
- **P16 may still change.** We import it from `build/p16` and record its commit hash in every result.
- **The brief's own limit.** Audio quality is already solved for these teams. The link to network sync is an inference, and there is no figure for hours lost. The deck says both.

**Owner follow-ups, for the README:** listening scores from 1 to 5, a run between two real computers, a run with cloud speech services, your own voice as the director.

## k. Build order

1. Fetch. Align, and check the aligner on joined digits. Freeze and hash the mark script.
2. Relay with its tests. Loopback guard and socket test.
3. aiortc peers, jitter buffer, slate, marks, director. One clean run by hand on dev clips.
4. **Stop and report to you:** first alignment numbers on dev clips, before any test run.
5. Marks grid on the test clips. WebSocket line and transport table.
6. Backchannel check and `NetLine` in the agent. Whole agent over both transports.
7. Smart Turn anchor. Audio model, text model, fusion, int8, curves.
8. Turn A/B. Faults. `reproduce --check`.
9. Tabs, demo, deck, README, report, PR.

If time runs short, the text model shrinks first, then Spanish. The headline, the backchannel test and the Smart Turn comparison stay.

## l. What changed after approval

- **The stall rule (approved 23 December).** Section i said runs on a busy machine would be marked, not removed. Now a call counts in the "steady" rows only if our own sound clocks never fell more than 40 ms behind. Every table also shows all calls made, and the count set aside. Above 1 in 5 in any condition, the run stops. The rule came after the first dev runs, which were spoiled and discarded, and before any test call.
- **The word start.** CTC alone was about 75 ms late. The start is now the quietest point just before the first letter. Chosen on one half of the digit clips, checked on the other.
- **59 test marks, not 60.** One take had room for only four spaced words.
- **One call at a time.** The test grid takes about 105 minutes plus reruns, not 85.
- **The mark channel was measured by itself**, with 400 messages in each mode, because 20 marks are too few to show a loss.
- **First tries are the headline (decided 23 December, after 106 test calls).** The stall rule stopped the grid at 2% loss, with 8 of 22 calls stalled. The orchestrator then chose the first try of each of the 252 planned calls as the headline, with steady calls beside it, and dropped the reruns. No test call had been run twice. Both rows had been seen when that choice was made. This replaces the stall rule above.
- **"Mm-hmm" may last 0.9 s, not 0.6 s.** The first try of the playback, with one synthetic hum of 0.67 s, stopped the agent. The limit was raised, and a rule for hums that Whisper misspells ("mmmhum") was added. Both were set on six voices outside the measured set and one hum from a voice inside it (`am_michael`), then frozen before the measured set was run. No clip of that voice counts in the headline. It has its own rows.
- **A wait after the judge says no: 1.2 s.** Chosen from the real pauses with Smart Turn's scores, before the 30 sentences were made.
- **The audio model kept its first epoch.** The second did worse on the held-back clips. So 91.1% on those clips is not a test score.
- **Training used more memory than planned:** 4.0 GB at its peak, not 1.5 GB. At least part of that is the saved layers' file, read through the page cache.
- **The 30 pause sentences failed the target.** Ours cut in on 28 and Smart Turn on 24, against 3 allowed. The halves had been spoken apart. After seeing that, `turns --set pauses --made flow` was added: the same sentences spoken in one go, then cut. Ours 20, Smart Turn 19. The first run stays the result.
- **`run_turns.py` changed after the "mm-hmm" rules were frozen**, only to add `--made flow`. The rules in `turns/ears.py` and `turns/short_words.py` did not change.
- **Four targets are missed and marked xfail:** the 30 sentences, coughs (3 of 10), the WebSocket at 2% loss alone, and 0.9 s for the whole agent.
- **The first start of the transport grid was stopped after 95 seconds**, because our own transcript job had woken up beside it. Nothing had been written or seen.
- **The whole agent's wait is not split by stage.** The call logs don't hold the parts.
- **The text model had one epoch, not three.** The epoch took 36 minutes on the shared cores, far over the 18 asked for, because the limit was only checked between epochs. It now stops after five steps if one epoch won't fit.
- **The text model learned from 1,603 transcripts, not 4,484.** Writing down every clip takes too long on one thread. It hears English only.
- **The text model's window overran.** I booked 22 minutes and held it for about 38, because the time limit was only checked between epochs. P18's test calls started late.
- **Fusion is frozen before it meets a test clip.** `eot fuse --fit` chooses the weights on the 397 held-back clips and writes `outputs/results/fusion.json`. Scoring refuses to run if a model under it has changed.
- **`eot compare` came after the scores.** It shows what words and pitch each add, from saved scores. Nothing was chosen with it.
