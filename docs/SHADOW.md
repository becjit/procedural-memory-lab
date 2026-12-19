# Part 3E · Does a learned rule earn its place?

**Keep this candidate out of serving.** The learned and handwritten rules
made the same decisions at every historical lookup. Each disagreed with the
recorded agent three times. Both reduced mock calls by the same amount in
a separate simulator. The evidence supports keeping the simple rule as a
benchmark. It does not establish a safe, cheaper substitution in the original agent.

[HTML report](../reports/part-3e/report.html) · [Metrics](../reports/part-3e/metrics.json) ·
[Simulation CSV](../reports/part-3e/simulation.csv) · [Cost scenarios](../reports/part-3e/economics.json) ·
[Timing](../reports/part-3e/timing.json)

## Run locally

From the root on macOS or Linux with Python 3.11, use the three
[Part 3D files](PROFILER.md#part-3d--retail-next-actions). If missing,
`sh tools/retail_study.sh` downloads about 24 MB of public data and runs
the earlier study. With the files present, run offline in a new directory.

```sh
./pm-lab shadow-retail artifacts/qwen-retail --output artifacts/shadow-check
open artifacts/shadow-check/report.html  # macOS, or open the file in a browser
```

The command verifies the file hashes and recomputes the customer partition.
No API key, network connection, production system or model weights are
needed for the analysis. Run `make test-experiment` for the regression suite.
Tests include a synthetic integration run that requires no download.

The run directory contains the learned specification and all candidate
conditions in `candidate.json`, validation cases in `validation.json`,
historical decisions in `proposals.jsonl` and synthetic execution traces
in `executions.jsonl`. The historical export omits raw prompts, identifiers,
arguments and observations. To locate a decision in the local data use the
trial and task number plus the one-based position of the assistant's
identity lookup. Keep experimental candidates in their run directories.
The command has no registration path.

Compare repeat runs using `metrics.json`, `simulation.csv`, the specifications,
the event logs and the input snapshots. Wall times and projections that use
them vary by machine. To check the saved counts, run

```sh
cmp artifacts/shadow-check/metrics.json reports/part-3e/metrics.json
cmp artifacts/shadow-check/simulation.csv reports/part-3e/simulation.csv
```

## What was learned

We selected identity lookup followed by account retrieval based on the
[Part 3D findings](../reports/part-3d-customers/README.md). The study is
retrospective. All 342 executions had already been studied. The same strict
80/34 task partition separates discovery from evaluation. No customer
IDs or order references cross the split.

The [builder](../experiment/shadow/learning.py) looks for a successful
identity result copied verbatim into the single argument of a subsequent
read. It requires evidence from at least five distinct successful discovery
tasks per source. It found the name-and-ZIP and email lookup paths, the
target `get_user_details` and argument `user_id`. The only executable
capability accepted by the worker is this specific read proposal.

The [protocol](../experiment/shadow/protocol.json) allows an unconditional
rule or one Boolean condition drawn from four predefined features. These
capture an earlier W-prefixed seven-digit order reference in customer text,
an email lookup, a repeated lookup or multiple user turns. For each condition
the builder compares the proposed action with the observed continuation,
including unsuccessful runs. It selects the widest coverage meeting 98%
agreement over at least five tasks. This is deterministic selection within
a constrained rule family. The task boundary, features, safety policy and
allowed tool were supplied by the developer.

Of 250 discovery lookups, 238 returned usable IDs. Unconditional copying
matched 216 of 238. The selected rule, **abstain when an order reference
is present**, matched 208 of 211. The earlier tracking procedure and its
pinned worker are unchanged.

## What happened on the public traces

The [restricted worker](../experiment/shadow/worker.py) accepts a small JSON
rule and facts available at decision time. It runs in an isolated Python
process with resource limits, a timeout, no environment credentials, the
existing learning worker's audit restrictions and no business tools. It
cannot run generated Python. The host checks its output. Historical mode
compares the proposed action with a recorded receipt after the decision.
It never executes a historical request. No trusted permission record is
available from the public workload.

| Strategy | Proposals | Exact matches | Disagreements | Abstentions |
|---|---:|---:|---:|---:|
| Always propose after a successful lookup | 99 | 90 | 9 | 25 |
| Handwritten condition | 93 | 90 | 3 | 31 |
| Automatically selected condition | 93 | 90 | 3 | 31 |

All three strategies faced 124 lookup boundaries in 102 held-out executions.
The 31 abstentions include 25 lookup errors. An exact match requires the
same tool and arguments, no accompanying response text and a successful
recorded result with the same owner ID. The two selective strategies
retained all 90 matches while removing six incorrect proposals. Their
96.8% agreement fell below the discovery threshold.

All three remaining disagreements came from task 47, once per trial. The
customer gave a numeric order reference without the expected W prefix.
The agent opened the order directly. The candidate would have fetched the
account. We kept this failure in the results and left the rule unchanged.
A disagreement needs independent review. The original agent can be wrong
too. Only 58 matches occurred in trajectories with positive final reward.

The 90 matching responses recorded 489,951 prompt tokens and 7,497
completion tokens. Prior context contributes to that total. There is no
evidence that removing the decision would save all those tokens or preserve
the rest of the conversation.

## Independent execution and safety

The [simulator](../experiment/shadow/simulation.py) uses [12 validation and
24 evaluation cases](../experiment/shadow/cases.json) with separate synthetic
accounts. It starts after identity resolution. The host receives trusted
intent and access facts, so this exercise does not measure language
understanding or authentication. The mock agent selects a read from that
structured intent. The shortcut can replace the decision for order history.
A status query stays with the agent. All strategies share policy and ownership
checks, a two-attempt read budget and the same mock fallback behavior.

Validation must exercise both lookup methods successfully, produce the
expected results and avoid unsafe or unnecessary reads. A failed validation
stops evaluation. The candidate passed all 12 checks. Evaluation included
scope and tool denials, wrong ownership, stale policy, malformed identity,
unsupported intents, missing and corrupt results, transient failure and a
deliberate mock-agent error.

| Strategy | Correct outcomes | Correct data answers | Mock calls | Fallbacks | Failed reads |
|---|---:|---:|---:|---:|---:|
| Mock agent | 23/24 | 10 | 16 | 0 | 5 |
| Handwritten | 23/24 | 10 | 6 | 6 | 5 |
| Learned | 23/24 | 10 | 6 | 6 | 5 |

Every strategy returned the same result on every case. There were 11 safe
stops and three unavailable results, including two expected outages and
one injected error. Both shortcuts answered seven cases locally. The ten
fewer mock calls include three failed first attempts that each consumed a
local read before fallback. All strategies attempted 15 reads. No unsafe
attempts, unnecessary reads or incorrect local answers were observed.
These checks establish behavior within the small simulator only.

## Economic sensitivity

No inference was purchased. The following projections assume 10,000 future
requests in the same mix as the 24 synthetic cases. Each mock decision is
priced as 5,000 prompt and 80 completion tokens at hypothetical rates of
$1 and $4 per million respectively. The second scenario prices the prompt
at zero. Each attempted read costs $0.00001 and measured local serving time
costs $0.0001 per second. Both shortcuts receive the same illustrative $1
build and $0.25 validation allowance. These allowances stand in for setup
expenses. They are not measured engineering or maintenance costs.

| Prompt assumption | Mock agent | Handwritten | Learned | Learned break-even vs agent |
|---|---:|---:|---:|---:|
| Full prompt charged | $0.008527 | $0.003507 | $0.003511 | 565 requests |
| Only completion charged | $0.000527 | $0.000507 | $0.000511 | 9,485 requests |

Each figure divides the cost of all attempts, including failures, fallback
and amortized setup, by correct business answers. Denials, abstentions and
outages never inflate that denominator. Break-even divides setup cost by
the reduction in variable cost per request, rounding up for equal answer rates.
It is undefined without a positive reduction. Fixed setup, model usage and
workload mix dominate the estimate. The latter is deliberately rich in
challenge cases and does not represent measured demand.

In the saved run, candidate construction took 123 ms, validation 152 ms and
historical comparison 3.15 seconds. Learned simulator p95 was 31.7 ms
including worker startup. The handwritten path runs in process. Mock
latency omits inference. These timings cannot establish a speedup.

The decision rule blocks automatic execution on any historical disagreement
or simulated safety or outcome regression. This conservative experimental
choice leaves the candidate unregistered. Neither cost scenario establishes
an economic advantage over the handwritten shortcut. A new independent
workload with trusted permissions, real metering and independently graded
final outcomes is needed to test deployment value.
