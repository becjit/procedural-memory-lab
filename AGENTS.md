# Working on Procedural Memory Lab

Read the [README](README.md) and the relevant experiment guide before editing.
[Design briefs](docs/design/README.md) preserve historical prompts and specs.
Use the current guides and Makefile for commands and expected behavior.

The research question is whether reuse lowers **total cost per successful task**
while preserving correctness and safety. Compare against simpler approaches.
Count failed attempts, fallback calls and the cost of building and validating
procedures when estimating savings.

## Local workflow

Run from the repository root with Python 3.11 on macOS or Linux.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-test.txt -r requirements-experiment.txt
make test-experiment
make demo
```

- Add regression cases alongside the affected suite. Run the two Make targets
  above for code changes. They match offline CI. Plain `pytest` discovers only
  `tests/` by default, and `make test` covers only the first two milestones.
- Run `make canary-preflight` to check frozen inputs and simulator isolation
  locally. For container changes, use the matching Docker target in the
  [test matrix](README.md#tests-and-docker).
- Keep changes focused. Preserve unrelated staged and unstaged work. Update
  the relevant experiment guide when a command or behavior changes.

## Serving and learning

- Keep construction outside the request path. In [serving](semantic/serving.py),
  similarity proposes a candidate. Check intent, parameters, identity,
  ownership, scope, policy and tool permissions before any read, including
  fallback reads. Abstain on ambiguity and reject unauthorized access.
- Follow the [learning pipeline](docs/LEARNING.md). Treat generated code as
  untrusted. Use the restricted worker and explicit tool capabilities. Never
  import generated Python into the harness. Validate on independent records,
  near-misses and denied requests before registration.
- Keep experimental candidates in their run directory. Preserve existing
  versions under `procedures/generated/`. The tracking lookup in v1 used a
  mock builder. Opus proposed the v2 specification.

## Reproducibility and safety

- Preserve frozen manifests, source traces, procedure bundles and published
  reports. Write fresh runs under ignored `artifacts/`. Version new experiments
  separately. Never refresh historical hashes just to make a check pass.
- Keep the [shared scorer](procedural_memory_m2_handoff/README.md) in place.
  `canary/pins.json` and `learning/data/config.json` pin it and its importers.
  Part 1 provenance also records the configuration hash. Even a path-only
  refactor can break verification.
- Calibrate on `semantic/data/development.json` only. Keep held-out labels out
  of routing and tuning. Compare strategies on identical initial states with
  the same fallback settings. Report incorrect executions separately from
  abstentions and fallback errors.
- CI uses a lexical stand-in. Follow the [BGE reproduction steps](docs/SEMANTIC.md#reproduce)
  for the embedding result. Distinguish synthetic runs from official benchmark
  scores, measured charges from projections, and verified checks from skipped ones.
- Default to mocks. Get explicit approval before paid calls, live Jev,
  cloud provisioning or production access. Keep call, token and spend limits
  enabled. Use [local model configs](docs/MODELS.md) and keep credentials
  out of Git, logs and traces.
