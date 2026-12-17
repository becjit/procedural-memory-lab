# Contributing to Procedural Memory Lab

A useful first contribution is a reproduction from a clean checkout, a
minimal synthetic failure case, or a fix for a confusing setup step.
[Browse starter issues](https://github.com/becjit/procedural-memory-lab/issues?q=is%3Aopen+is%3Aissue+label%3A%22good+first+issue%22).

## Reproduce a run

Follow the [quickstart](README.md#quickstart) on Python 3.11. For a fresh
mock run, check the printed output directory for these files.

| File | Expected result |
| --- | --- |
| `budget.json` | Status `complete`, 400 rows |
| `metrics.csv` | Four strategies, 100 requests each |
| `traces.jsonl` | One decision per strategy and request |

The mock demo and CI use a lexical stand-in. To replicate the research
result, follow the [BGE guide](docs/SEMANTIC.md#reproduce) and compare
decisions, answers, fallbacks and grades with the [saved traces](reports/part-2-bge/traces.jsonl).
Wall time and latency will vary. For a mismatch, open a
[reproduction issue](https://github.com/becjit/procedural-memory-lab/issues/new?template=reproduction.yml)
and include the first differing synthetic case ID.

## Submit a change

1. Branch from `main`. Keep each change focused and include a regression test
   in the relevant suite for behavior changes.
2. Keep held-out data, historical reports and generated procedures intact.
   Use development data for calibration. Give new experiments their own
   versions. See the [scorer note](procedural_memory_m2_handoff/README.md)
   before changing imports.
3. Run `make test-experiment`, `make demo` and `make canary-preflight`.
   These checks work offline after setup. Plain `pytest` only runs part of
   the suite. For Docker changes, run the [matching target](README.md#tests-and-docker).
4. In the pull request, describe the behavior, evidence, commands run and any
   checks skipped. Distinguish mock outcomes, model measurements and estimates.

Use simulated orders and the restricted [procedure worker](docs/LEARNING.md#design-and-limits).
Keep credentials, customer data, private traces and local output out of Git
and public issues. A bug report or pull request never requires paid inference.
