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

A call counts in the "steady" rows only if this machine's own sound clocks never fell more than 40 ms behind. The rule never looks at where the marks landed.

The rule came after the first dev runs, not before them. In those runs other work held the CPU, and our own audio source stalled for up to 750 ms, which looked like packet loss. Those early dev files were discarded. The rule was then fixed in code before any test clip was played through the network.

Every table shows two rows: the steady calls, and every call that was made. It also counts the calls set aside in each condition. If that is more than 1 in 5, the run stops.

## Local only

Everything this build runs binds 127.0.0.1: no STUN or TURN server, no cloud account, no microphone. Tests check it.

One exception happened before the build began. On 23 December 2026 I ran a few short probes of WebRTC inside headless Chrome, with a generated tone. Chrome opened UDP sockets on 0.0.0.0 and used mDNS on port 5353. The probes were closed the same day, and Chrome's WebRTC is not used in this build. The two browser tabs are screens for two Python peers, over a local WebSocket.

## Contributing

Commits and pull requests follow `~/Desktop/code/GITHUB-WORKFLOW.md`. Read it before any git or GitHub command.

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.
