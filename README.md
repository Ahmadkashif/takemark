# Takemark

Remote audiobook direction: the director's take marks stay pinned to the narrator's words.

P17 of a 20-build voice AI portfolio: **Turn-taking Over the Network**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** Publishers' in-house audiobook directors and production houses.

**The problem, in their words** (paraphrased from research notes): "The director in New York marks retakes on a PDF while the narrator records in LA."

**Status:** Being built.

## Run it

From this folder, once it is built:

```
./vl -m p17_turntaking demo
./vl -m pytest p17_turntaking -q
```

`./vl` runs the shared environment of the study-track workspace on 8 of the 16 cores at low priority. Outside that workspace, use any Python 3.12 environment with numpy, scipy, torch (CPU) and the packages in `requirements-extra.txt`.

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

## Contributing

Commits and pull requests follow `~/Desktop/code/GITHUB-WORKFLOW.md`. Read it before any git or GitHub command.

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.
