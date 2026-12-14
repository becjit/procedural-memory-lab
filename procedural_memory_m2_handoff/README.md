# Milestone 2 results scorer

A standard-library scorer for router traces (`tools/score_results.py`) and its
unit tests. `m2` and `pilot` import it.

The path is kept as-is on purpose: `canary/pins.json` and
`learning/data/config.json` pin the scorer and its importers by SHA-256, and
the Part 1 provenance records hash that config. Moving it would invalidate those
frozen runs. The original design brief now lives in
[`docs/design/milestone-2/`](../docs/design/milestone-2/).

```sh
python3.11 procedural_memory_m2_handoff/tools/score_results.py artifacts/<run>/traces.jsonl
```
