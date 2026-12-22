# Takemark

Remote audiobook direction: the director's take marks stay pinned to the narrator's words.

P17 of the voice AI study track: **Turn-taking Over the Network**. Private repo.

**Customer:** Publishers' in-house audiobook directors and production houses.

**Their pain:** "The director in New York marks retakes on a PDF while the narrator records in LA."

**Status:** Not started.

## Run it

From this folder, once it is built:

```
./vl -m p17_turntaking demo
./vl -m pytest p17_turntaking -q
```

`./vl` runs the shared voicelab environment on 8 of the 16 cores at low priority.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p17.html`
- `CLAUDE.md`: the rules the building agent follows.
