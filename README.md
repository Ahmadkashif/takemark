# Takemark

Remote audiobook direction: the director's take marks stay pinned to the narrator's words.

P17 of a 20-build voice AI portfolio: **Turn-taking Over the Network**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** Publishers' in-house audiobook directors and production houses.

**The problem, in their words** (paraphrased from research notes): "The director in New York marks retakes on a PDF while the narrator records in LA."

**Status:** Built.

## Run it

From this folder:

```
./vl -m p17_turntaking demo                 # two tabs; press M to mark a word
./vl -m p17_turntaking demo --no-browser    # the same story in the terminal
./vl -m p17_turntaking reproduce --check    # do the saved results still hold?
./vl -m p17_turntaking reproduce            # the commands behind every table
./vl -m pytest p17_turntaking -q
```

`./vl` runs the shared environment of the study-track workspace on 8 of the 16 cores at low priority. Outside that workspace, use any Python 3.12 environment with numpy, scipy, torch (CPU) and the packages in `requirements-extra.txt`.

## What it measured

**How far a mark lands from its word.** 252 calls, 1,239 marks, first tries, in milliseconds from the aligner's word start.

| Line | Middle | 95 in 100 within | Worst |
|---|---|---|---|
| clean | 0.7 | 2.2 | 94.2 |
| loss 5% | 0.8 | 4.2 | 11.5 |
| 150 ms of extra round trip | 0.9 | 5.8 | 19.0 |
| loss 5%, jitter and the extra trip | 0.8 | 6.4 | 112.5 |

A stamp of when the click arrives is 134 ms off on a clean line and 381 ms off on the worst one. The aligner itself has a middle error of 5 ms on test digits, and is sometimes over 100. So the answer key is a larger error than the network.

**The rest, against the spec**

| Test | Result | Target |
|---|---|---|
| WebRTC, slowest 5%, 2% loss against clean | +0% | up to +20%: met |
| WebSocket (loss modelled), the same | +2% alone, +107% with 150 ms more round trip | visibly worse: missed at 2% loss alone |
| Hums that stopped the agent | 2 of 10, both "uh-huh" | 2 at most: met |
| Coughs that stopped it | 3 of 10 | 2 at most: missed |
| Real interruptions | 10 of 10 stopped it, quiet after 220 ms at worst | 300 ms: met |
| Our end-of-turn model, 1,583 English test clips | 91.7% (90.3 to 93.1). Smart Turn on the same clips: 92.8% (91.5 to 94.1) | about the same |
| Sound, words and pitch together, same clips | 93.2% (91.9 to 94.4) | better than sound alone: +1.5 points (0.4 to 2.5) |
| The same on 3,904 real pauses | 73.1%. Sound alone 72.3%, Smart Turn 71.2% | against sound alone, could be zero |
| One decision on the CPU, int8 | 76 ms on 1 thread, 31 ms on 4 | 50 ms: only with 4 threads |
| 30 sentences with a pause inside, cut in on | ours 28, Smart Turn 24, a 0.8 s timer 15 | 3 at most: **missed** |
| Whole agent, middle wait | 3.0 to 3.2 s, all models on this CPU | 0.9 s, meant for cloud services: missed |

- **Neither end-of-turn model reads a mid-sentence pause well on these synthetic voices.** In the test, the halves were spoken apart. A second version, added after seeing the first result, cuts one spoken sentence in two: ours 20, Smart Turn 19, the timer 15.
- **After a hum the agent goes on, but with a gap of about 0.8 s.** If Whisper is too slow on a busy computer, the agent stops to be safe.
- **Words helped a little, and pitch gave no clear gain.** Words need a transcript for every pause, which took 0.4 to 2.5 s here. So the live agent listens to sound only.
- On real pauses, our models and Smart Turn trade cut-ins against waiting on almost the same line (`p17_turntaking/outputs/trade.png`).
- Smart Turn's published 94.26% was not reproduced here. We ran 2 of its 10 test files, and the cause was not found.
- On a clean line WebRTC is 197 ms slower than the WebSocket in the middle. It has a 100 ms buffer at each end, and the WebSocket's agent end has none.
- TCP loss is modelled, and congestion control is left out.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p17.html`
- `CLAUDE.md`: the rules the building agent follows.

## Which runs count

**The headline uses the first try of every planned call: 7 conditions, 3 seeds, 12 readings, 252 calls.** No call is left out and none is chosen.

Beside it, a second row shows only the "steady" calls. In those, this machine's own sound clocks never fell more than 40 ms behind. Both rows say how many calls they hold.

How it came to be this way:

1. In the first dev runs other work held the CPU. Our own audio source stalled for up to 750 ms, which looked like packet loss. Those early dev files were discarded.
2. So a stall rule was fixed in code before any test call. A stalled call would be set aside and run again later. Too many of them would stop the run.
3. The rule stopped the test grid at 2% loss, where 8 of 22 calls had stalled. By then 106 of the 252 planned calls had been made, once each. The run stopped before any was run again.
4. The project's orchestrator then moved the headline to first tries, and dropped the reruns. **Both rows had been seen when that choice was made.** The stalled calls stay in the results file and in the headline.

One marked word, `test02-4`, was missed in all 21 calls that held it, on a clean line too. Its best match was 0.38 to 0.39, and the scripted director needs 0.55. That is a limit of the director, not of the network. The word counts as a miss in every share.

## Local only

Everything this build runs binds 127.0.0.1: no STUN or TURN server, no cloud account, no microphone. Tests check it.

One exception happened before the build began. On 23 December 2026 I ran a few short probes of WebRTC inside headless Chrome, with a generated tone. Chrome opened UDP sockets on 0.0.0.0 and used mDNS on port 5353. The probes were closed the same day, and Chrome's WebRTC is not used in this build. The two browser tabs are screens for two Python peers, over a local WebSocket.

## For the owner, not in the build

- Score 10 sentences from 1 to 5 by ear, on a clean and a bad line.
- Run it between two real computers.
- Run the agent with cloud speech services, for the 0.9 s target.
- Be the director with your own voice.

## Contributing

Commits and pull requests follow `~/Desktop/code/GITHUB-WORKFLOW.md`. Read it before any git or GitHub command.

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.
