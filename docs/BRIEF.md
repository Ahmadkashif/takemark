# Customer brief: P17 Turn-taking Over the Network (Takemark)

From `learning/research_notes/project-customer-briefs.md`, written 22 Dec 2026 around the user's pick. Page: https://claude.ai/artifact/QxpTtjo35z6ZncwyL9KsLu

**Scope:** Small add-on

**Customer:** Publishers' in-house audiobook directors and production houses

**Their pain:** "The director in New York marks retakes on a PDF while the narrator records in LA."

**Evidence:** Sourced industry · fit inferred. Vault entry `niches/recording-studios/frontlist-narration-casting/buy.md` in `~/Desktop/code/problem-discovery-index/problem-index/`.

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

## Before saying it in public

- The vault says the audio is solved and the pain is everything around it. Linking that to WebRTC sync is my inference.
- The vault gives no figure for the hours lost.
