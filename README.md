# Procedural Memory Lab

**When can code safely take over a repeated agent decision and lower the
cost per successful task?** Procedural Memory Lab finds repeated steps in saved
agent traces and tests whether a learned procedure beats a handwritten rule.

We studied [342 simulated retail runs](reports/part-3d-qwen/README.md).
After identifying a customer, should the agent fetch their account details?
For 14 previously unseen customers, **the learned and handwritten rules tied**.
Both abstained 31 times. On 90 of 93 proposed lookups, both matched the
agent’s next tool call and arguments.

**Why we rejected automatic execution.** All three disagreements came from
one task repeated across three trials. The customer gave an order number
without the expected `W` prefix. Both rules would have fetched the account.
The agent opened the order directly. Under our [evaluation protocol](docs/SHADOW.md),
even one disagreement blocks automatic execution pending review. We haven’t
established whether replacing this step preserves task success or saves money.

By Abhijit Mazumder, with contributions from Codex. [MIT License](LICENSE) ·
[Contributing](CONTRIBUTING.md) · [Reproduce the study](docs/SHADOW.md#run-locally)

## Part 3A · Profile an existing agent

From the repository root with Python 3.11 on macOS or Linux, run

```sh
./pm-lab demo --examples
```

Open the printed `report.html` path. The demo profiles nine synthetic requests
with simulated prices. Four requests used `get_order_details`. Two asked
for a tracking number and two asked for order status. The report
shows the model calls, associated costs and evidence missing for safe reuse.

The [local profiler](docs/PROFILER.md) needs no extra packages, API keys,
agent instrumentation or model downloads. Try `./pm-lab analyze ./traces/ --metadata-only`
on an approved export in JSON, JSONL, OTLP JSON or the saved Opus canary format.
Omit `--examples` from the demo to hide request wording.

Try `./pm-lab analyze examples/gemini-cli/streams` on [seven captured Gemini
CLI runs](examples/gemini-cli/README.md). The unmodified CLI executed local
tools with scripted model responses. The profiler found two recurring
workflows and insufficient evidence to estimate savings.

For a [Claude Code metadata inventory](docs/PROFILER.md#claude-code-metadata-inventory),
run `./pm-lab claude-inventory ./approved-projects/`. It groups tool sequences
across sessions and reports recorded token usage without exporting prompts or commands.

## Part 3B · Check whether repeated operations serve similar requests

Run `./pm-lab discover-retail` for a dependency-free example. Tracking and
status requests use the same tool. The [discovery guide](docs/PROFILER.md#part-3b--workflow-discovery)
shows how to freeze a separate sample of Claude Code sessions, compare
wording with cached local BGE embeddings and rank groups by associated cost.
This step never runs historical commands or changes the procedure registry.

## Part 3C · Find recurring steps inside larger tasks

Use the [sub-workflow guide](docs/PROFILER.md#part-3c--sub-workflow-discovery)
to analyze the same frozen discovery sessions. The report separates tool
calls from model responses, measures recorded result sizes and compares
next-action prediction with a simple frequency baseline. The experiment
uses local models and aggregate outputs.

## Part 3D · Test whether repeated retail calls are predictable

Run `sh tools/retail_study.sh` to fetch three public Qwen retail trial files
(about 24 MB) and open the printed report path. The [study protocol](docs/PROFILER.md#part-3d--retail-next-actions)
reserves 34 of 114 tasks for evaluation. It compares simple frequency rules,
checks exact tool arguments and lists counterexamples. In the
[342 recorded executions](reports/part-3d-qwen/README.md), a rule that passed a
resolved user ID to account retrieval matched 92 of 98 held-out proposals.
The product lookup rule matched 6 of 66. These are behavioral matches.
Safe reuse and savings remain unverified. No inference or business tools run.

In the [customer-independent follow-up](reports/part-3d-customers/README.md),
the account rule matched 90 of 99 proposals across 14 held-out customers.
No customer IDs or order references crossed the new split. Run
`./pm-lab customers-retail artifacts/qwen-retail` with the same files.

## Part 3E · Shadow evaluation of a learned account lookup

[The offline study](docs/SHADOW.md) learned when to propose an account read.
It matched 90 of 93 proposals, exactly tying a handwritten rule. Both
reduced mock calls from 16 to 6 in an independent simulator with identical
outcomes. Three historical disagreements blocked automatic execution.
Savings remain hypothetical. [Inspect the report](reports/part-3e/report.html)
or run `./pm-lab shadow-retail artifacts/qwen-retail` with the Part 3D files.

## Quickstart

Use Python 3.11 on macOS or Linux. The default demo uses deterministic
mocks and the saved Opus trace. No API key, model weights or network access
are needed after installing the pinned dependencies.

```sh
git clone https://github.com/becjit/procedural-memory-lab.git
cd procedural-memory-lab
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-test.txt -r requirements-experiment.txt
make demo              # configurable runner with mock backends
make test-experiment   # full offline test suite, as run in CI
```

Look in the printed `artifacts/experiment-…/` directory. A complete demo
produces four strategies in `metrics.csv` and 400 decisions in `traces.jsonl`.
The demo uses a lexical stand-in. To reproduce the results below, follow
the [pinned BGE instructions](docs/SEMANTIC.md#reproduce).

## Part 2 · Finding the right procedure

[![A simulated request for order W7300001 makes the original router abstain. The BGE router finds the tracking lookup, verifies access and returns T-715 locally.](docs/tracking-demo.svg)](reports/part-2-bge/example.json)

This [demo request](reports/part-2-bge/example.json) motivated the experiment.
Keyword rules also solved it. We excluded it from the 100 held-out requests.

The [retrieval experiment](docs/SEMANTIC.md) compared four strategies on
identical synthetic orders. Two strategies illustrate the trade-off.

| Strategy | Correct local lookups out of 55 eligible | Incorrect local executions out of 45 ineligible | Requests sent to mock fallback |
| --- | ---: | ---: | ---: |
| Normalized keywords | 51 | 1 | 48 |
| BGE + learned procedure | 48 | 0 | 52 |

<details>
<summary>What happened when a customer asked how to use a tracking ID?</summary>

In [case 910-075](reports/part-2-bge/traces.jsonl#L297-L300), the customer
asked for instructions. Keywords triggered a lookup. BGE abstained, but the
mock fallback still looked up the number. Both paths made an unnecessary
read. This is why we count local execution errors and end-to-end reads separately.

</details>

[Results](reports/part-2-bge/metrics.csv) · [400 paired traces](reports/part-2-bge/traces.jsonl) ·
[Reproduce with the pinned BGE model](docs/SEMANTIC.md#reproduce)

CI runs the mock comparison. The published BGE run used local embeddings
and a mock fallback. [Cost projections](docs/SEMANTIC.md#timing-and-costs)
depend on assumed call prices. Live savings remain unverified.

## How reuse works

```mermaid
flowchart TD
    subgraph Learning
        A[Successful saved trace] --> B[Propose and compile a procedure]
        B --> C[Validate on independent cases]
        C -->|Pass and register| D[Versioned registry]
    end
    subgraph Serving
        E[New request] --> F[Retrieve and check intent]
        F -->|Match| G[Validate arguments and access]
        G -->|Authorized| H[Isolated read and result check]
        F -->|Abstain| I[Fallback agent]
        I -->|Tool request| J[Enforce read permissions]
    end
    D -.-> F
```

Learning runs separately from serving. Both paths use simulated tools.
[Swap models](docs/MODELS.md) or [inspect the evaluation architecture](docs/ARCHITECTURE.md).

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
| `pm-lab`, `experiment/profile/` | Local workload discovery and evidence checks |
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
