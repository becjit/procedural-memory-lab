# Procedural Memory Lab

Can an agent learn a read-only workflow from a successful tool call and
recognize when to reuse it safely? This CPU-ARC-inspired capstone compares
a learned tracking lookup with simpler alternatives on synthetic retail
requests. It measures routing accuracy, unsafe reads, latency and cost.

By Abhijit Mazumder, with contributions from Codex. Licensed under the
[MIT License](LICENSE).

## Quickstart

Use Python 3.11 on macOS or Linux. The default demo uses deterministic
mocks and the saved Opus trace. No API key, model weights or network access
are needed after installing the pinned dependencies.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-test.txt -r requirements-experiment.txt
make demo              # configurable runner with mock backends
make test-experiment   # full offline test suite, as run in CI
```

Runs write fresh, timestamped directories under `artifacts/` and never modify
tracked files. [Swap the embedding, LLM or procedure builder](docs/MODELS.md)
using [YAML configurations](configs/).

## Headline result · Finding the right procedure

The [retrieval experiment](docs/SEMANTIC.md) reuses the validated Part 1 Opus
procedure. The original router missed “gimme the tracking # for #W7300001”.
The new path returned `T-715` locally. [Compare the two decisions](reports/part-2-bge/example.json).

On 100 frozen synthetic requests the BGE path correctly handled 48 of 55
eligible lookups locally and made zero incorrect procedure executions.
Normalized keyword rules handled 51 but executed on one near-miss. The mock
fallback made that same mistaken read after BGE abstained. The experiment
measures routing and local execution. Live fallback economics remain open.

[Results](reports/part-2-bge/metrics.csv) · [400 paired traces](reports/part-2-bge/traces.jsonl) ·
[Reproduce with the pinned BGE model](docs/SEMANTIC.md#reproduce)

CI runs only the dependency-free lexical substitute
(`python3.11 -m semantic --model lexical`). The BGE numbers above need the
model dependencies in [requirements-semantic.txt](requirements-semantic.txt)
and the revision-pinned weights described in the reproduce steps.

## Experiments

Each experiment runs offline with mocks by default. Paid or live paths need
explicit flags and keys and are documented separately.

| Experiment | Question | Details | Offline run |
| --- | --- | --- | --- |
| **Part 2** · Semantic retrieval | Does embedding retrieval find the right procedure for reworded requests without unsafe executions? | [docs/SEMANTIC.md](docs/SEMANTIC.md) | `make test-semantic` |
| **Part 1** · Trace to procedure | Can a read-only procedure be built from one saved Opus fallback, validated and reused? | [docs/LEARNING.md](docs/LEARNING.md) | `python3.11 -m learning demo --path "$(mktemp -d)/v1"` |
| Canary | A two-task, budget-capped Opus 5.5 run behind an approval gate | [docs/CANARY.md](docs/CANARY.md) | `python3.11 -m canary preflight` |
| Pilot | Model-only vs V3 with fallback vs V4 with a Jev decision on ten retail scenarios | [docs/PILOT.md](docs/PILOT.md) · [status](PILOT_STATUS.md) | `python3.11 -m pilot` |
| Milestone 2 · Simulated retail routing | Rules, workflow, V3 and mocked V4 routers on a frozen retail split | [MILESTONE_2_PROGRESS.md](MILESTONE_2_PROGRESS.md) | `make smoke` |
| Milestone 1 · Divisor counts | How often can one hand-written function answer a new question? | [docs/DIVISORS.md](docs/DIVISORS.md) | `python3.11 -m cpu_arc --repeats 30` |

Part 1 was also called Milestone 4 during development. Git tags `part-1` and
`part-2` identify those checkpoints.

### Part 1 · Construct a procedure from a saved trace

The [offline walkthrough](docs/LEARNING.md) uses a real Opus 5.5 fallback
from Task 25 and a **mock builder**. It checks a read-only procedure on
independent simulated records and registers it for a separate V3 reuse run.
[Inspect the evidence](procedures/generated/tracking_lookup/v1/reasoning.json)
or [replay another compatible trace](docs/LEARNING.md#other-traces).

In the [live v2 construction experiment](docs/LEARNING.md#live-opus-result),
Opus 5.5 proposed the tracking lookup spec. The compiled procedure passed
17 checks and answered both unseen tracking requests without model calls.
The frozen pilot and canary use their original registry.

### Canary and pilot

The two-task [Opus 5.5 canary](docs/CANARY.md) has a separate approval gate,
fixed limits and no Jev path. `preflight` and `rehearse` stay offline.

The [evaluation pilot](docs/PILOT.md) uses ten frozen retail scenarios with
matching initial states. The default backends are mocks. No keys, provider
SDKs or network connections are needed. It reports synthetic smoke outcomes
separately from upstream τ-bench rewards. Jev is the typed decision step from
TypeSafe. Its optional SDK pin is in [requirements-jev.txt](requirements-jev.txt),
and no live Jev result is reported.

## Tests and Docker

| Target | Covers |
| --- | --- |
| `make test-experiment` | All offline suites (CI) |
| `make test` | Milestones 1 and 2 only |
| `make docker-semantic`, `make docker-learning`, `make docker-pilot`, `make docker-m2` | Network-isolated container runs. Base images are pinned by digest |

## Repository layout

| Path | Contents |
| --- | --- |
| `experiment/`, `configs/` | Configurable runner and model adapters |
| `semantic/`, `reports/part-2-bge/` | Part 2 retrieval and its frozen report |
| `learning/`, `procedures/generated/` | Part 1 construction pipeline and validated procedures |
| `canary/`, `pilot/`, `m2/` | Earlier retail experiments |
| `cpu_arc/`, `data/` | Milestone 1 divisor benchmark and frozen dataset |
| `procedural_memory_m2_handoff/` | Trace scorer shared by `m2` and `pilot`. Its path is pinned by hash |
| `docs/` | Experiment write-ups, [architecture](docs/ARCHITECTURE.md) and [archived design briefs](docs/design/) |

## Relation to CPU-ARC

This is an independent experiment inspired by
[Belcak et al., *CPU-ARC: Agentic Reasoning Caching for on-CPU Reasoning Reuse*](https://arxiv.org/abs/2611.09891).
It is not a reproduction of the paper and does not test the paper's reported
speedups.

- **Construction** ([§2.2](https://arxiv.org/html/2611.09891#S2.SS2)): Part 1 builds one
  read-only procedure from one saved source-model trace and validates it. There is no
  multi-function network or iterative judging.
- **Invocation**: Part 2 retrieves the procedure with a small CPU embedding model and
  deterministic checks. There is no fine-tuned target model
  ([Appendix D](https://arxiv.org/html/2611.09891#A4)).
- **Evaluation** ([§3](https://arxiv.org/html/2611.09891#S3)): synthetic retail requests
  with frozen labels and mocked fallbacks replace the paper's benchmarks and model judges.

[Milestone 1](docs/DIVISORS.md#relation-to-cpu-arc) has a section-by-section mapping
for the original divisor slice.
