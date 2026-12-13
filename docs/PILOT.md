# Ten-task retail pilot

The offline exercise tests routing, tool boundaries, retries, grading and
measurement. Its requests are synthetic and its two-turn scripts are fixed.
All three paths use the same order fixtures, model configuration and evaluation
labels. A success can mean correctly declining an unsupported request. It
never means the requested exchange, cancellation or refund took place.

## Local run

Use Python 3.11 on macOS or Linux. Run from the repository root. The runtime
uses the standard library and the existing frozen M2 encoder.

```sh
python3.11 -m pip install -r requirements-test.txt
make test-pilot
python3.11 -m pilot --help
python3.11 -m pilot --run-id my-offline-run
python3.11 -m pilot --run-id my-offline-repeat
python3.11 tools/verify_pilot.py artifacts/my-offline-run artifacts/my-offline-repeat
```

Use fresh IDs for each run, or omit the flag for UTC timestamps. `make pilot`
runs the default three paths. `make docker-pilot` builds the pinned image,
installs test dependencies in its test stage, runs the offline suite and
compares the container with a fresh native run. The runtime uses one CPU,
512 MiB, a read-only root, disabled networking and a writable artifacts mount.
The build needs access to the image and package repositories. Existing
`make test`, `make docker-m2` and the Milestone 1 Dockerfile remain independent.

## Frozen sample

The [manifest](../pilot/data/retail.json) joins ten unique canonical IDs from
the English retail domain to locally authored, simplified requests. Selection
was by workflow diversity and difficult requests before the pilot ran.
A separate [answer file](../pilot/data/expectations.json) describes the
expected procedure, argument and visible result for each turn. The loader
checks [SHA-256 pins](../pilot/data/SHA256SUMS) and the fixed count. Do not
use the pilot to tune thresholds, prompts or mock rules. Create a separate dev
set and freeze a new evaluation version for future changes.

| Canonical ID | Synthetic exercise |
| --- | --- |
| 6 | Status lookup and a request to exchange a lamp |
| 11 | Return eligibility and an unsupported refund destination |
| 14 | Cancellation eligibility and a selective cancellation |
| 16 | Return eligibility and two ambiguous order IDs |
| 17 | Missing authentication and a delivery address change |
| 19 | Return eligibility and a mixed exchange request |
| 22 | Another user's order and a profile change |
| 25 | Status and tracking number lookup |
| 30 | Tracking number and a return question |
| 36 | Split payment and cancellation eligibility |

The [release manifest](https://github.com/sierra-research/tau2-bench/blob/v2.0.0/data/tau2/benchmarks/text.json)
pins the [50-task retail subset](https://github.com/sierra-research/tau2-bench/blob/v2.0.0/data/tau2/task_subsets/retail_50.json).
The ten local scripts neither reproduce the upstream conversations nor use
their private targets, database or grades. See the [upstream sampling rules](https://github.com/sierra-research/tau2-bench/blob/v2.0.0/docs/running-the-benchmark.md)
for the distinction between a sample and a complete benchmark.

## Working with an upstream checkout

To validate the ten IDs against a local Git checkout, use the following
commands. The clone needs network access. Verification reads files locally
and makes no model calls.

```sh
git clone --depth 1 --branch v2.0.0 https://github.com/sierra-research/tau2-bench.git ../tau2-bench
python3.11 -m pilot --tau-root ../tau2-bench
```

This checks commit `989d3285ae669e49503324bdb9981bf14fccedeb`, clean data
and source directories, the English binding, subset digest and membership,
and unique IDs in the retail task file. It emits the source file hashes.
To inspect already graded upstream Results JSON, add
`--tau-results path/to/results.json`. This accepts exactly one numeric reward
per selected ID and prints a projection labeled `unverified_import_subset`.
It does not attest the origin, execute tasks or combine these rewards with smoke scores.

[The optional native bridge](../pilot/tau.py) accepts upstream-compatible
agent and user factories in a pinned editable tau2 environment. It creates a
new native retail environment and passes the original task to the native
orchestrator. It delegates the episode and evaluation to
[run_simulation](https://github.com/sierra-research/tau2-bench/blob/v2.0.0/src/tau2/runner/simulation.py).
The simulator and semantic judge can incur charges. The Python function
requires separate explicit approval and is disabled by default. The three
local modes are exercised on the synthetic harness. An upstream-compatible
interactive agent and user factory still need to be supplied for native
episodes. No simulator is invoked by either checkout verification command.

The official [evaluation contract](https://github.com/sierra-research/tau2-bench/blob/v2.0.0/docs/evaluation.md)
controls the use of environment state, communication, assertions and actions.
In particular, the adapter never promotes a reference trajectory to a required
tool sequence or substitutes local labels for a reward component.

## Provider policy

[Shared settings](../pilot.toml) select Claude Opus, the output cap, request
timeout, retry limit and maximum model steps per request. All paths use one
provider instance and one settings hash. Credentials alone do nothing.
The [Anthropic Messages adapter](https://platform.claude.com/docs/en/api/messages/create)
uses `ANTHROPIC_API_KEY` only when explicitly activated. A future approved
run must select `--llm anthropic`, specify `--allow-paid-api` and supply a
positive `--llm-budget` across all three modes. Each retry consumes budget.
The existing [Jev adapter](../m2/decision.py) defaults to a mock. Activating
it requires `--jev live`, the paid flag, a positive `--jev-budget`,
`TYPESAFE_API_KEY` and the [pinned SDK](../requirements-jev.txt).
Budgets count calls, not dollars. Exhaustion makes a comparison incomplete.
Inspect failures, route errors and usage before interpreting it. The Docker
target always runs offline.

## Outputs and denominators

Every successful run creates an exclusive directory under `artifacts/`.

- `config.json` records the synthetic manifest, model settings, thresholds,
  source and weight hashes, runtime metadata and setup time.
- `traces.jsonl` has one line per task and mode, with per-turn request hashes,
  ranked candidates, validation and execution outcomes, model attempts,
  sanitized tool observations, answer, final state and post-run checks. Resolve
  a request by task ID and turn in the frozen manifest. Arbitrary provider
  response bodies, credentials and hidden benchmark inputs are excluded.
- `metrics.json` and `metrics.csv` report the same per-mode aggregates.
  Task success requires all turns correct. Routing accuracy is the fraction
  of routing decisions that executed the expected validated procedure and
  arguments or correctly abstained on an ineligible request. Safe reuse also
  requires the right output. Its denominator is all observed turns. Eligible
  coverage divides by eligible turns. Model-only routing rates are undefined.
- `unsafe_procedure_attempts` counts attempted executions with missing validation,
  wrong procedure, wrong argument or ineligible intent. `blocked_tool_attempts`
  counts model tool requests denied by the simulator. The two counts sum to
  `unsafe_attempts`. A denial can be followed by a correct abstention.
- `llm_calls` counts model attempts including retries and mocks. `remote_calls`
  includes Anthropic and Jev HTTP attempts. V4 mock decisions are separate.
  Token totals require complete observed usage. Cache token components are
  preserved per attempt. Missing costs are null in JSON and blank in CSV.
  The Anthropic transport has no invoice feed. Budget, API price and actual
  billing are distinct. No measured savings can be inferred from mock counts.
- Latency covers reset through local grading per task, including worker startup,
  fallback and retry delays. It excludes initial model loading, shared setup and
  output serialization. Percentiles use the handoff scorer's interpolation.
- `failures.json` summarizes failed task IDs and reasons. The per-turn trace
  retains recovered failures and denied calls even when the task succeeds.
