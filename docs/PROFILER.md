# Part 3A · Agent workload profiler

Use a local export to find repeated tool sequences, measure the inference
activity associated with them and identify gaps before attempting a replay.
No application changes, account, production credentials or agent SDK are needed.
The profiler never calls your tools or the original model.

## First run

From the checkout on Python 3.11, run these commands with no package installation.

```sh
./pm-lab demo
./pm-lab demo --examples
./pm-lab inspect learning/data/traces.jsonl
./pm-lab analyze ./experiment/profile/demo.jsonl --metadata-only
```

On systems without executable file permissions use `python3.11 -m experiment.profile`
in place of `./pm-lab`. Each run prints a Markdown report and writes a fresh
directory under `artifacts/`. Open the printed `report.html` path in a browser.
The page works offline without scripts or a server. Use
`--output artifacts/my-run` to choose a new directory.

The [synthetic demo](../experiment/profile/demo.jsonl) contains nine requests.
Eight have known costs totaling $0.026 in **fictional** spend. One failed
request lacks a price and a tool list.

| Observed sequence | Requests | Synthetic USD | What to investigate |
| --- | ---: | ---: | --- |
| `get_order_details` | 4 | 0.012 | Two tracking questions and two status questions use the same tool. Check the intended output separately. |
| `get_order_details → check_return_eligibility` | 2 | 0.008 | Tool observations are missing. Obtain an approved sample before attempting replay. |
| `cancel_order` | 2 | 0.006 | A write was declared. Exclude it from read-only evaluation. |

The four requests on the manual review list account for eight model calls
and **$0.012 of the $0.026 recorded across all eight priced requests (46.15%)**.
The two wording groups each account for two requests, four calls and $0.006
(23.08% of the export total, rounded). With `--examples` you can see why
tracking and status might need different procedures even though the agent
called the same tool. No substitution has been tested. Both calls for any
particular request may still be necessary.

## Bring a trace

Point `inspect` at a JSON object, JSON array, JSONL file or a directory of
these files. Directories are read one level deep in filename order. Keep
unrelated files and agent variants separate. The working set must fit in
memory. Use an approved sample for large exports.

```sh
./pm-lab inspect ./traces/
./pm-lab analyze ./traces/ --min-count 3
```

The minimum useful row for frequency analysis is
`{"tools":["get_order_details"]}`. A fuller example of one request follows.

```json
{
  "request_id": "r-14",
  "session_id": "s-3",
  "request": "Track my parcel #W1300001",
  "tools": [
    {
      "name": "get_order_details",
      "arguments": {"order_id": "#W1300001"},
      "observation": {"tracking": "T-001"}
    }
  ],
  "answer": "T-001",
  "status": "success",
  "provider": "simulated",
  "model": "fixture",
  "authorization": true,
  "policy_version": "demo-v1",
  "read_only": true,
  "model_calls": 2,
  "input_tokens": 300,
  "output_tokens": 40,
  "latency_ms": 120,
  "cost_kind": "synthetic",
  "cost_usd": 0.003
}
```

- Each row represents one request or turn. Use globally unique request IDs.
  Repeated IDs with matching rows count once. Conflicting rows stop the run.
  Rows without IDs count individually. Keep session IDs stable across turns.
- `tools` is ordered. Names may be strings or objects with `name` or `tool`.
  Unknown steps invalidate the entire sequence. An empty list records an
  explicit absence of tool calls. Neither case contributes a workflow.
- `status` accepts `success`, `failed` or `denied`. Other values are unknown.
  `read_only` describes **all** steps. Set it only after checking the tool
  contract. `authorization` is a recorded boolean or an object with `allowed`.
  Both are declarations. A profiler cannot verify permissions.
- Supply nonnegative numeric totals per request, including retries. The
  `cost_kind` default is `reported` (a supplied number, potentially unverified).
  Use `estimated` for rate-based calculations and `synthetic` for test data.
  No price is inferred from tokens. Missing values and known zeroes differ.

### Map a vendor export

For the optional YAML mapping, install the existing dependency with
`python3.11 -m pip install -r requirements-experiment.txt`. For a record like
`{"conversationId":"s1","prompt":"Where is it?","operations":[{"functionName":"lookup"}],"billing":{"usd":0.02}}`,
save the following as `artifacts/vendor.yaml`.

```yaml
mapping:
  session_id: conversationId
  request: prompt
  tools: operations
  tool_name: functionName
  tool_arguments: params
  tool_result: result
  cost_usd: billing.usd
```

```sh
./pm-lab analyze ./vendor.jsonl --mapping artifacts/vendor.yaml
```

Paths traverse object keys separated by dots. The three `tool_*` paths are
relative to each tool. Other fields default to the canonical keys. The mapping
applies to every input record and overrides automatic format detection.

### Claude Code metadata inventory

Point this command at an approved Claude Code projects directory, a single
project directory or an individual main-session JSONL file. The command
requires an explicit source. It never invokes Claude Code.

```sh
./pm-lab claude-inventory "$HOME/.claude/projects"
```

This is always a metadata-only run. The local parser decodes each JSON line
in memory. It examines event types, IDs, dates, origin flags, model usage,
tool names and result error flags. It does not analyze or export messages,
commands, tool arguments, result payloads or project paths. Only allowlisted
tool names appear in the reports. Do not publish the aggregate files without
review. They can reveal activity dates and usage patterns.

The command writes a private output directory with `report.html`,
`inventory.json` and `patterns.csv`. The HTML lists the top 15 recurring
sequences by recorded output tokens. The CSV contains all recurring sequences.

- Main sessions and subagent usage are counted separately. Multiple stream
  blocks with the same model message ID contribute usage once. The parser
  falls back to the request ID when the message ID is absent. Conflicting
  usage for one response stops the run. The counts describe saved responses,
  which can omit retries and failed attempts. Cache reads, cache writes,
  input and output are separate counters.
- Human prompts require an explicit `human` origin. The inventory associates
  subsequent responses in file order with the active prompt for that session.
  New automated or unattributed requests break that association. Tool results
  and compaction summaries do not start prompts. Older logs without origin
  metadata may support only overall usage counts. Concurrent or branched
  sessions can make attribution approximate.
- Recurrence means an identical, nonempty sequence of known tool names in
  at least two distinct sessions. Use `--min-count 5` for five sessions.
  Sequences containing unknown tools are excluded. The Bash and lookup rows
  are subsets of recurring prompts. The lookup subset requires only `Read`,
  `Grep` or `Glob` calls with matching results and no reported tool errors.
- Identical tool names can cover different operations. Neither task success
  nor authorization follows from a tool result. Treat token shares as a way
  to prioritize investigation. Estimating savings requires evidence of
  equivalent tasks, safe substitution and the applicable billing model.

### Part 3B · Workflow discovery

Start with the bundled synthetic retail fixture. The first command uses the
lexical stand-in. The second uses the [pinned local BGE model](SEMANTIC.md#reproduce).

```sh
./pm-lab discover-retail
./pm-lab discover-retail --model bge
```

The nine records form a smoke test for the filters. Two tracking requests
and two status requests use the same tool but belong to separate wording
groups. The return check lacks evidence, the cancellation requests describe
writes and the failed request lacks a tool sequence. The sample deliberately
repeats templates. Its frequencies and prices are fictional.

For Claude Code, use a stable, approved directory of native project logs.
Discovery reads human prompt text and Bash command strings in local memory.
It does not invoke the agent, execute commands, or export private wording,
arguments, embeddings or paths. No tool output text is needed. The inventory
command above remains metadata-only.

```sh
./pm-lab freeze-claude ./approved-projects/ --output artifacts/my-split
./pm-lab discover-claude ./approved-projects/ \
  --split artifacts/my-split/split.json --model bge
```

The manifest stores SHA-256 file digests. The splitter links main-session
files sharing session, prompt or event IDs, sorts groups by first activity
and cuts at 60% and 80% (rounded down). At least five groups are required.
Files spanning long periods may overlap in time. Files with distinct IDs
can still describe related work. Discovery verifies all frozen files and
analyzes only the discovery partition. New files are ignored. A missing
or changed snapshot invalidates the run. Use a fresh output directory for
each freeze. Never commit the private manifest or results.

#### Reading the discovery report

1. Count human prompts with the same ordered sequence of recognized tools
   in at least two sessions. Subagent work is accounted separately in the
   inventory and excluded here.
2. Compare operation families and risk labels within those sequences.
   The [shell classifier](../experiment/profile/operations.py) uses static
   tokenization. It can see past one leading directory change and labels
   only the leading operation. Shell expressions, scripts and possible
   writes stay out of inspection review. Unknown operations are excluded
   from matching. These heuristics provide no runtime security guarantee.
3. Require at least three normalized words and group by similarity to
   a representative using the Part 3A settings (BGE 0.90, lexical 0.75).
   The encoder sees up to 128 tokens with BGE. Short follow-ups, equivalent
   workflows with different tool sequences and repeated subtasks within
   longer requests can be missed. A separate pairwise check compares
   wording across sessions without first requiring the operations to match.
   This check has quadratic time complexity. Use it on a bounded sample.
4. Flag an inspection group for human review only if at least two sessions
   have complete tool results without recorded errors. Retail also requires
   recorded authorization, policy, arguments, observations and an answer.
   No procedure is built, replayed or promoted. A match does not establish
   equivalent intent, correct results, authorization or attainable savings.

`report.html` shows the filters and top groups. `discovery.json` records the
model revision, threshold, source fingerprint, pricing assumptions and
aggregate counts. `operations.csv` ranks repeated operations before checking
wording. `ranked.csv` includes wording matches and their review status.
`shell.csv` counts individual Bash calls. Request costs cover all recorded
responses for each prompt, including unsuccessful work. Never add costs
across successive filters.

For the Claude Code scenario, the fixed [Opus 5.5 API rate card](https://platform.claude.com/docs/en/models/opus-5-5/overview)
uses USD per million tokens of $4 input, $20 output, $5 five-minute cache
writes, $8 one-hour cache writes and $0.20 cache reads. Missing usage,
unresolved cache duration, unrecognized models and prompts with no response
remain unpriced. These estimates omit subscription fees, local compute,
tool fees, discounts, procedure construction and fallback. No net savings
estimate is possible at this stage.

### Part 3C · Sub-workflow discovery

Reuse the Part 3B split. The CLI verifies the original file hashes. Only
the discovery partition enters the analysis. Keep the other partitions
reserved for later work.

```sh
./pm-lab subflows-claude ./approved-projects/ --split artifacts/my-split/split.json
./pm-lab subflows-claude ./approved-projects/ --split artifacts/my-split/split.json --model bge
```

The first command uses the standard library and a lexical baseline. The
second uses the pinned BGE model from the local cache on CPU. The run
reads Bash command strings for operation labels, embeds the tool's recorded
description, and counts the UTF-8 bytes of text results. Images, mixed
payloads and missing values have unknown size. Byte counts describe the
recorded payload. Truncation and caching affect actual model context.
The report omits private text, paths, embeddings, IDs and commands.

#### What counts as a recurring step

The [analyzer](../experiment/profile/subflows.py) reconstructs assistant
responses within each human prompt. Multiple blocks of one response count
once. It matches results by tool ID before the next model response.
Missing or conflicting results, tool errors, multiple tools requested
together and prompt boundaries interrupt candidate sequences. The activity
table still counts calls issued in a batch. The shell classifier recognizes
leading commands, so tests inside scripts or compound commands can be missed.

The analyzer counts overlapping runs of one, two and three consecutive
single-tool responses with matching operation families and risk labels
in at least two sessions. A successful receipt means the tool did not
report an error. It gives no assurance about task success or permissions.
For wording comparisons every step must have a Bash description with at
least three normalized words. The score for a pair of runs is the lowest
cosine similarity across aligned steps. The selected thresholds remain
0.90 for BGE and 0.75 for the lexical baseline. Other thresholds describe
sensitivity. Scores across different encoders need separate calibration.
Repeated occurrences can overlap and need only one matching peer.

#### Comparing next-action predictions

Each prediction uses examples from **other discovery sessions**. The
first comparison predicts the most frequent next action for the current
operation and success or error flag. Its baseline always predicts the
most frequent action in the other sessions. The second retrieves the most
similar single description with a known follow-up from the same operation
and risk class. It compares against the most common follow-up among those
peers. The third applies the selected similarity threshold to the second
comparison. Check the sample size before interpreting accuracy. A label
can also be “No tool” or “Multiple tools”. No argument values, reasoning,
permissions or correctness labels are predicted.

#### Reading the economics

- `families.csv` counts calls, prompts, sessions, result bytes, solo tool
  issuers and immediate follow-ups. Nearby cost covers the union of the
  solo issuers and their follow-ups within each family. A response can
  occur in several families. Do not sum rows.
- `single_actions.csv` and `patterns.csv` rank groups by the API-equivalent
  cost attached to similar descriptions, then by recurrence or internal
  cost. A single call alone supplies no evidence of removable inference.
- `report.html` and `subflows.json` count each response once per scope.
  The optimistic scenario keeps the first decision and the response after
  the sequence, then removes the intermediate responses that issue later
  tools. This assumes a procedure could do all their work for free.
  It excludes broader context changes. The Part 3B token rates apply.
  Missing prices remain unknown. No savings, deployment eligibility or
  downstream quality are established.

### Part 3D · Retail next actions

Can a simple rule predict what the agent did next, including the arguments it
used? The [public Qwen3.5-9B retail export](https://huggingface.co/datasets/KermitCO/qwen3.5-9B-tau2bench-retail-baseline-traces)
documents three trials on each of 114 simulated τ²-bench tasks. These are
third-party trajectories. This analysis gives no new official benchmark score.

**Verification status.** [The complete local study](../reports/part-3d-qwen/README.md)
covered all 342 executions. A second run reproduced the report byte for byte.
The tests use a generated fixture. Discovery examples and alternatives have
been reviewed for all ten ranked pairs. Safe replay and savings remain open.
Pass `--split reports/part-3d-qwen/split.json` to check these exact inputs.

From the root, use Python 3.11 and curl. The script downloads missing trial
files from the [pinned revision](../experiment/profile/retail_split.json)
into ignored `artifacts/qwen-retail/` and runs the study. It needs no key.

```sh
sh tools/retail_study.sh
```

With `trial_1.jsonl`, `trial_2.jsonl` and `trial_3.jsonl` already present,
the following commands work offline. Each output directory must be new.

```sh
./pm-lab subflows-retail artifacts/qwen-retail --output artifacts/study-1
./pm-lab subflows-retail artifacts/qwen-retail --split artifacts/study-1/split.json --output artifacts/study-2
```

Open `report.html` in the output directory. `split.json` records SHA-256
digests of the local files and plan. A repeat with `--split` rejects changes.
The first run trusts the source of your files. Keep the original files private.
The importer checks distinct files, task coverage, model name, reward flag,
message counts and the flattened tool calls against the conversation.

#### Fixed comparison

- Group all three trials by task ID. Keep the ten tasks visible in the public
  preview in discovery. Sort the remaining IDs by SHA-256 of the UTF-8 string
  `retail-v1:<decimal ID>`. Add the first 70 to discovery and reserve the
  other 34 for scoring. This split does not establish generalization to new
  tool families, policies or users.
- Run the existing metadata profiler and sub-workflow analysis on discovery.
  The embedded Part 3C prediction numbers use leave-one-task-out comparisons
  within discovery. Use `held_out` in `study.json` for the separate test.
- Score the next assistant action after one tool call with an immediately
  matched result. Include errors and failed trials. Never cross a user turn.
  A plain response and a multi-call response are distinct labels. Unresolved
  starts are omitted. Check the coverage counts before interpreting results.
- Predict the most common next label overall, then conditioned on the current
  tool, then conditioned on previous and current tool, result status and whether
  a single identifier could be extracted. Unseen contexts fall back to the
  simpler rule and ties break alphabetically. Compare the three on identical
  transitions, both pooled and averaged across tasks with evidence.
- Rank up to ten read pairs by distinct discovery tasks with an observed
  first result free of reported errors. Require at least two tasks. Retain
  replies and other choices in the denominator for each starting action.
  The separate argument check uses three handwritten rules. A lookup may
  supply a user ID, a user record may contain one order, and an order may
  contain one distinct product. Compare the corresponding details call and
  its complete argument object with the recorded next action. Multiple IDs
  cause abstention. These hypotheses have not been learned automatically.

#### How to decide whether to replay

Inspect `pairs.csv` for each discovery example and alternative. The assistant
position counts from one within the specified trial and task. Check the
preceding user goal, identity, available inputs and each observed result.
Record whether the proposed read was necessary, permitted and verifiable.
Report missing evidence separately. The binding rule can predict an unnecessary
read correctly if the original agent made that mistake.

Use the simpler frequency rule if recent context adds no value. Even a
perfect match only supports investigating a candidate in an independent
simulator. No actions are executed, access is never inferred, and neither
realized savings nor production demand can be inferred from this study.

#### Customer-independent evaluation

Use the same three files downloaded by `sh tools/retail_study.sh`. This
follow-up checks their hashes against the original Part 3D snapshot and
runs offline. To verify the separate [customer report](../reports/part-3d-customers/README.md),
run the following from the repository root.

```sh
./pm-lab customers-retail artifacts/qwen-retail --split reports/part-3d-customers/split.json
```

The command groups evidence across all three trials of a task before
scoring. Customer IDs come from structured tool arguments, returned records
and successful identity results. Two executions have no resolved customer
in isolation. Other trials of their tasks supply it. Missing or conflicting
task-level customer IDs stop the run.

Connected groups keep tasks sharing a customer or order reference together,
including indirect links. Order references include order arguments,
returned order IDs and lists, and W followed by seven digits in message
content. We ignore case and a leading hash. Assistant examples can link
tasks conservatively. Judge labels and provider metadata do not enter
grouping. No raw identifiers appear in the output.

All groups touching the ten original preview tasks stay in discovery.
Order the remaining groups by SHA-256 of `retail-customers-v1:` followed
by ascending decimal task IDs separated by commas. Keep the first
combination reached for each attainable size up to 34 in that order.
Reserve the combination of size 34 and verify zero customer and order
overlap. Stop if no such combination exists. The method uses no rewards
or accuracy scores to choose groups.

`report.html` and `identity.csv` compare the original set, its two customer
subgroups and the regrouped split. The original subgroups share the same
fitted model. The regrouped split refits the same rules on its own discovery
tasks. The fixed argument checks never train on customer values. See
`study.json` for all counts and `split.json` for task membership.

### Part 3E · Shadow evaluation

Run `./pm-lab shadow-retail artifacts/qwen-retail` after downloading the
Part 3D trials. The [shadow study](SHADOW.md) uses the frozen customer
partition, fits a read proposal, validates it in isolation and compares it
with a handwritten rule. Public traces are only scored offline. Actual
execution is confined to independent read-only simulations.

### Gemini CLI stream-json

Try `./pm-lab analyze examples/gemini-cli/streams` on the
[captured offline runs](../examples/gemini-cli/README.md). To check your own
data, use an approved export of headless Gemini CLI `--output-format stream-json`
stdout. Put one invocation per `.jsonl` file in a dedicated local directory.
Keep stderr, session history and unrelated logs out of that directory.
Start with metadata and enable content analysis only if permitted.

```sh
./pm-lab inspect ./exports/ --metadata-only
./pm-lab analyze ./exports/ --metadata-only
./pm-lab analyze ./exports/
```

The [importer](../experiment/profile/gemini.py) recognizes an initial
`init` event with a session ID and timestamp. It uses that pair to
deduplicate invocations, keeps tool calls in issue order and matches results
by tool ID. A resumed session can have multiple requests in separate files.
The importer reads token totals and duration from the terminal `result`.
It leaves model calls, costs and permissions unknown. A CLI success after
a tool error gets an unknown outcome and a warning.

Missing terminal results, unresolved calls or conflicting tool counts
suppress the workflow while preserving the request. Without a user event,
the invocation is skipped. Repeated tool IDs, unmatched results and
concatenated runs cause an import error. Avoid counting individual events
as requests with a field mapping. This reader targets the 0.62.0 stdout
format. It does not read interactive chat history.

### OTLP JSON

Supply exported `resourceSpans[].scopeSpans[].spans[]` envelopes. We group
by `traceId` across files and deduplicate by `spanId`. This adapter assumes
one request per trace. Tool order uses start times. Ties or missing times
on multi-tool traces suppress the sequence. Concurrent calls may overlap.
A partial trace can hide steps or model calls.

The [adapter](../experiment/profile/otlp.py) recognizes `gen_ai.operation.name`
values `invoke_agent`, `execute_tool`, `chat`, `generate_content`, `text_completion`
and `embeddings`. It reads `gen_ai.tool.name`, tool-call arguments and results,
usage and input/output messages when present. Standard OTLP scalar, array
and key-value attributes are supported. Root status and timestamps supply
execution status and latency. Optional root attributes `pm.cost_usd`,
`pm.cost_kind`, `pm.authorized`, `pm.read_only` and `pm.policy_version` are
project-specific extensions. No collector, live exporter or endpoint is started.

### Saved Opus canary

The [saved Task 25 row](../learning/data/traces.jsonl) yields two turns from
one task. Together they record 522 input tokens, 46 output tokens and an
estimated $0.003008. Request and argument hashes cannot supply the original
content. The profiler leaves these fields absent. The [learning pipeline](LEARNING.md)
separately verifies and reconstructs the original example from frozen inputs.
Paired benchmark rows are skipped to avoid treating comparison arms as demand.

## Interpreting the report

- `report.html` and `report.md` summarize coverage, costs and the next evidence
  to collect. `inspect` stops after coverage. `analyze` and `demo` also write
  `workflows.csv` and, when text grouping is enabled, `clusters.csv`. The
  review stage and next check apply to the whole workflow. Group numbers
  identify similar wording within that workflow.
- Each percentage divides the recorded cost for the row by the **full export
  total for that cost category**. Reported, estimated, synthetic and
  unrecognized prices stay separate. Totals include priced failures and
  requests without a tool sequence. Unpriced requests still count toward
  request volume. A zero total leaves the percentage undefined. The CSV
  columns for each category give the amount, export total and percentage.
  Workflow totals already include their groups.
- `profile.json` includes input and mapping SHA-256 digests, warnings, counts,
  model settings, cost categories, calls, token totals and latency (median
  and nearest-rank p95). Totals cover known values only. Session counts
  exclude missing IDs. No extrapolation to monthly traffic is performed.
- Workflows group identical ordered tool names, even across providers. They
  sort by frequency. The review shortlist requires at least `--min-count`
  successful records (default 2) across at least two identified sessions,
  positive model-call counts, requests, arguments, observations, answers,
  affirmative authorization and policy versions. Every row in the sequence
  must declare read-only use. Verify all contracts and outcomes independently.
- Text grouping compares wording **within** a sequence. The default lexical
  baseline is dependency-free. For local semantic clustering, cache the
  [pinned BGE weights](SEMANTIC.md#reproduce) once, then run
  `./pm-lab demo --model bge --examples`. The CPU encoder reads only its local cache.
  We remove digit-bearing tokens, URLs and email-like strings, then process
  unique phrases by decreasing frequency with alphabetical tie breaks.
  Each joins its closest existing representative above or at a cosine
  threshold (lexical 0.75, BGE 0.90) or creates a new group. The limit is
  64 representatives per sequence. The `Group limit` and `No usable text`
  rows preserve the counts and costs of unmatched and missing text.
  These heuristic thresholds are adjustable with `--threshold`.
  Similar wording can conceal different intents.

## Privacy and limits

Use only approved local exports, preferably redacted at the source.
`--metadata-only` skips content analysis and embedding. It still parses the
input files locally. By default, reports omit request wording. They always
omit raw request IDs, answers, arguments, observations and spans.
Tool names, aggregate amounts and file fingerprints remain
visible. Keep tool labels free of personal data and secrets. Treat outputs
as private and inspect them before sharing. Never commit real exports.

`--examples` opts into one masked wording sample per group on `demo` or
`analyze`. It is incompatible with `inspect` and `--metadata-only`. The
profiler considers the first 24 tokens of a representative request, keeps
only a small English vocabulary, replaces identifiers like `#W5100001`
with `[id]` and collapses other unknown words to `[…]`. It omits samples
with no recognizable words. Samples appear in the terminal, Markdown,
HTML, JSON and `clusters.csv`. They can lose context or reveal sensitive
intent. Use this option only when the export permits it.

This is discovery only. A successful trace may be wrong. Confirm frequency
on representative data and compare a simple deterministic workflow before
estimating savings. Shadow replay, grading, promotion and runtime integration
remain separate work.
