# Customer brief: P17 Turn-taking Over the Network (Takemark)

Written 22 Dec 2026. The customer problem was picked from a research vault of real-world problems; this brief aims the build at it.

**Scope:** Small add-on

**Customer:** Publishers' in-house audiobook directors and production houses

**The problem, as the customer would put it** (a paraphrase from research notes, not a quote from a real person): "The director in New York marks retakes on a PDF while the narrator records in LA."

**Evidence:** Sourced industry · fit inferred. Research vault entry `niches/recording-studios/frontlist-narration-casting/buy.md`.

## What changes in the build

- On the WebRTC transport, add a data channel that carries the director's take marks ("retake from 'the river'"), stamped against the audio timeline.
- Measure how far each mark lands from its word under the spec's packet loss, jitter and RTT tests.
- The director's barge-in uses the same interruption path as the agent.
- Part B, the end-of-turn model, stays as specced for the agent story.

## The demo you show

Two browser tabs, narrator and director: the marks land on the narrator's waveform at the right word.

## The number that answers the pain

Alignment error (ms) between a mark and its audio at 0, 2 and 5% loss and at 150 ms extra RTT.

## Interview line

> Audio quality was already solved for these teams; the hard part is keeping a click in New York pinned to a word recorded in LA when the network wobbles.

## Limits and guardrails

- The vault says the audio is solved and the pain is everything around it. Linking that to WebRTC sync is my inference.
- The vault gives no figure for the hours lost.
