# Takemark

Remote audiobook direction: the director's take marks stay pinned to the narrator's words.

P17 of a 20-build voice AI portfolio: **Turn-taking Over the Network**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** Publishers' in-house audiobook directors and production houses.

**The problem, in their words** (paraphrased from research notes): "The director in New York marks retakes on a PDF while the narrator records in LA."

**Status:** Not started.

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

## Contributing

Commits and pull requests follow `~/Desktop/code/GITHUB-WORKFLOW.md`. Read it before any git or GitHub command.

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.
