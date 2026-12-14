# Procedural Memory Lab

Can an agent learn a read-only workflow from a successful tool call and
recognize when to reuse it safely? This CPU-ARC-inspired capstone compares
a learned tracking lookup with simpler alternatives on synthetic retail
requests. It measures routing accuracy, unsafe reads, latency and cost.

By Abhijit Mazumder, with contributions from Codex. Licensed under the
[MIT License](LICENSE).

## Run the capstone

Use Python 3.11 on macOS or Linux. The default demo uses deterministic
mocks and the saved Opus trace. No API key is required.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-test.txt -r requirements-experiment.txt
make demo
make test-experiment
```

[Swap the embedding, LLM or procedure builder](docs/MODELS.md) using
[YAML configurations](configs/). The configurable runner writes fresh
experiments under `artifacts/`. For the frozen comparison, see the
[Part 2 reproduction steps](docs/SEMANTIC.md#reproduce).
Git tags `part-1` and `part-2` identify the historical checkpoints.

## Part 2 · Finding the right procedure

The [retrieval experiment](docs/SEMANTIC.md) reuses the validated Part 1 Opus
procedure. The original router missed “gimme the tracking # for #W7300001”.
The new path returned `T-715` locally. [Compare the two decisions](reports/part-2-bge/example.json).

On 100 frozen synthetic requests the BGE path correctly handled 48 of 55
eligible lookups locally and made zero incorrect procedure executions.
Normalized keyword rules handled 51 but executed on one near-miss. The mock
fallback made that same mistaken read after BGE abstained. The experiment
measures routing and local execution. Live fallback economics remain open.

- [Part 1, trace to procedure](docs/LEARNING.md) is preserved at Git tag `part-1`.
- [Results](reports/part-2-bge/metrics.csv) · [400 paired traces](reports/part-2-bge/traces.jsonl) · [Run instructions](docs/SEMANTIC.md#reproduce)

```sh
make test-semantic
python3.11 -m semantic --model lexical  # dependency-free CI smoke run
```

## Milestone 4 · Construct a tracking procedure from a saved trace

The [offline walkthrough](docs/LEARNING.md) uses a real Opus 5.5 fallback
from Task 25 and a **mock builder**. It checks a read-only procedure on
independent simulated records and registers it for a separate V3 reuse run.
[Inspect the evidence](procedures/generated/tracking_lookup/v1/reasoning.json)
or [replay another compatible trace](docs/LEARNING.md#other-traces).

```sh
make test-learning
python3.11 -m learning demo --path "$(mktemp -d)/v1"
```

In the [live v2 construction experiment](docs/LEARNING.md#live-opus-result),
Opus 5.5 proposed the tracking lookup spec. The compiled procedure passed
17 checks and answered both unseen tracking requests without model calls.
The frozen pilot and canary use their original registry.

## Existing experiments

For the two-task [Opus 5.5 canary](docs/CANARY.md), run
`python3.11 -m canary preflight` and `python3.11 -m canary rehearse`.
Both commands stay offline. The canary has a separate approval gate,
fixed limits and no Jev path.

The [evaluation pilot](docs/PILOT.md) compares a model-only path, V3 with
model fallback, and V4 with a Jev decision and model fallback. It uses ten
frozen retail scenarios with matching initial states. The default backends
are mocks. No keys, provider SDKs or network connections are needed to run it.

```sh
python3.11 -m pilot
make test-pilot
make docker-pilot
```

The test target uses [the pinned test requirements](requirements-test.txt).
See [architecture and adapter guide](docs/ARCHITECTURE.md) and
[verification status](PILOT_STATUS.md). The pilot reports synthetic smoke
outcomes separately from upstream τ-bench rewards.

For the separate simulated retail experiment, see [Milestone 2 progress and
reproduction instructions](MILESTONE_2_PROGRESS.md). Run `make test` to check
both milestones and `make smoke` for the offline CPU retail benchmark.

## Milestone 1 · Positive divisor counts

This independent proof of concept asks how often a single hand-written function
can answer a new question. It runs locally on Python 3.11+ on macOS or Linux
using only the standard library. The tests require pytest.

## Run locally

From this directory, use a virtual environment if the pinned test packages are
missing. Only dependency installation needs a package index.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python3.11 -m pip install -r requirements-test.txt
python3.11 -m cpu_arc.dataset
python3.11 -m pytest -q
python3.11 -m cpu_arc --repeats 30
```

The last command creates a fresh UTC-named directory under `artifacts/`.
An explicit `--run-id` must be unused. The benchmark writes its effective configuration, a
copy of the dataset manifest, environment and source hashes, raw predictions
and timing samples, metrics, and counterexamples. To inspect one trace directly, run

```sh
python3.11 -c 'from cpu_arc.cache import procedure; print(procedure("Count the divisors of 36."))'
```

## Local results

The first measured run used CPython 3.11.11
on Apple silicon. Timings below cover all 160 requests including abstentions.
Each arm ran 30 passes for 4,800 latency samples.

| Arm | Correct answers on 120 positives | Correct rejections on 40 negatives | Overall exact | p50 | p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B · Exact lookup | 0 | 40 | 25% | 0.750 µs | 0.917 µs |
| C · Procedure | 88 | 40 | 80% | 2.459 µs | 21.125 µs |

C answered 73.3% of eligible questions, with 88 correct answers in 88 hits.
It solved 40/40 parameter changes, 24/40 wording changes and 24/40 combined
changes. Four phrasing templates account for all 32 missed positives. For
example, “How many different positive divisors are there for 484396?” falls
outside the grammar. None of the 40 negatives caused a false hit. B has no
exact repeats by construction, so its timings measure misses alone. A
second run matched all 320 decisions,
arguments and outputs. Run the commands above to regenerate results locally.

Arm A was skipped. These measurements cannot establish a model speedup,
a cost advantage or a break-even volume.

## What the arms do

- **A · Source model** defaults to an unscored stub. The optional
  [Anthropic Messages adapter](https://platform.claude.com/docs/en/api/messages/create)
  needs both the full `--allow-paid-api` flag and a local `ANTHROPIC_API_KEY`.
  A key alone has no effect. Select the model in [experiment.toml](experiment.toml)
  or supply another TOML file via `--config`. A future opt-in run sends one
  independent request per case, up to 160 billable calls, with no retries.
  It asks for an integer or ABSTAIN. Invalid responses count as errors.
  Provider errors stop the run and can leave partial artifacts. Only mocked
  transport tests have exercised this path. Never put keys in config files.
- **B · Exact lookup** starts with ten oracle answers to development prompts.
  It lowercases and collapses whitespace, preserving punctuation and values.
  It never learns from test requests or repeats.
- **C · Procedure** matches a complete, bounded ASCII question, parses one
  decimal integer in 1 through 1,000,000,000, and dispatches through an
  immutable registry. The limit bounds trial division. Each prime exponent
  contributes one plus that exponent to the divisor count. Bare “factors” and
  “divisors” mean all positive divisors. The grammar deliberately rejects many
  valid wordings. No input or model-generated code is evaluated. Both caches
  abstain on misses, even when A is enabled.

## Dataset and interpretation

[The manifest](data/manifest.json) fixes both file hashes, the seed and version.
[The generator](cpu_arc/dataset.py) uses complementary divisor pairs up to the
integer square root for gold answers. The verifier checks the frozen bytes
and compares the rows to a fresh generation without overwriting the fixtures.
There are 16 development cases and 40 test groups. Each group has an unscored
reference, a rewording, a new value in the original wording, and both changes
together. There are also 30 templated and ten hand-written negatives.
Only request text reaches a solver.

The router was written before generating the test instances. Test values and
normalized requests are separate from development. Grammar and templates
overlap, and the same author wrote both sets. This is an instance-level
holdout with correlated cases and a small vocabulary. Repeats do not add
independent observations. The rates describe this frozen mix. They cannot
predict accuracy on arbitrary natural language. Use a fresh split after tuning
against these failures.

- Accuracy counts a correct rejection only on unsupported inputs. Coverage is
  answers divided by all requests in the group. Hit accuracy uses only hits.
  Wrong-family rate divides misrouted answers by all requests. False-positive
  hit rate divides hits on negatives by negatives. Empty denominators yield null.
- Fallback required is the cache miss fraction. Actual fallback is zero.
  The end-to-end timer wraps one solver invocation, including trace creation.
  It excludes startup, loading, scoring and file output. Router timing includes
  normalization and pattern matching. Extraction covers parsing and bounds.
  Percentiles use nearest rank over observed samples of each stage. A skipped
  stage has no timing. Stage percentiles need not sum to total latency.
- CPU utilization is process CPU time divided by elapsed time for each arm's
  measurement loop, including sample collection, relative to one core. Peak
  RSS is the process high-water mark through that loop. Arms share the process.
  Timer overhead, machine load, fixed order and interpreter warmup matter at
  this scale. The first pass is included.
- Unavailable token counts and costs are null. No pricing is assumed.
  A later comparison would need measured build cost B, independent model cost
  S per request, local cost L per request and mean fallback cost F on misses.
  For miss rate m, break-even is ceil(B / (S − L − m × F)) only when the
  denominator is positive and the compared systems provide comparable service.

## Relation to CPU-ARC

This is an independent experiment inspired by [Belcak et al.](https://arxiv.org/html/2611.09891),
with a narrower scope than the paper.

| Paper section | Simplification here |
| --- | --- |
| [§2.2](https://arxiv.org/html/2611.09891#S2.SS2) | A human supplies the function, schema and rules. There is no builder analyzing source transcripts, planning subroutines, iterating with judges or compiling a function network. Regex routing and integer parsing replace embedding retrieval and learned extraction. |
| [§3](https://arxiv.org/html/2611.09891#S3) | Three perturbation categories are retained. Synthetic requests and an independent arithmetic oracle replace multi-benchmark runs and model judges. There is no transcript fidelity comparison or measured model billing. |
| [Appendix A](https://arxiv.org/html/2611.09891#A1) | The gas-law example combines multiple parameters and unit conversions. This slice has one scalar and one function. Gas calculations and combinations remain future families. |
| [Appendix D](https://arxiv.org/html/2611.09891#A4) | No invocation-log training corpus, augmentation, supervised fine-tuning or small target model. |

## Docker

The build installs the pinned test dependencies in a separate stage and
runs verification and pytest. The final stage uses a non-root user and
the standard library. The base image and test dependencies may need network
access during build. The benchmark itself can run with networking disabled.

```sh
docker build -t cpu-arc:local .
mkdir -p artifacts
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$PWD/artifacts:/app/artifacts" cpu-arc:local --repeats 30
```

The Docker Desktop build on Apple silicon verified all 160 frozen cases and
passed all 42 tests. The offline Linux ARM64 run
matched the native Mac run on the dataset manifest, Python source hashes and
all 320 predictions and routing traces after excluding timing fields.

| Arm | Mac p50 | Docker p50 | Mac p95 | Docker p95 |
| --- | ---: | ---: | ---: | ---: |
| Exact lookup | 0.750 µs | 0.750 µs | 0.917 µs | 1.083 µs |
| Procedure | 2.459 µs | 2.583 µs | 21.125 µs | 21.458 µs |

Each column includes abstentions. These observations come from one 30-pass
run per environment and do not isolate the effect of containerization.
