# Profile an external agent from saved stdout

Run this from the repository root with Python 3.11. You can inspect the
[seven captures](streams/) before running anything. The commands read local
files. They need no Gemini installation, credentials or model download.

```sh
./pm-lab inspect examples/gemini-cli/streams --metadata-only
./pm-lab analyze examples/gemini-cli/streams
```

Open the printed `report.html` path. Compare the two workflows with these
source files. Each row below describes entire requests.

| Export | Tool sequence | Requests | Evidence |
| --- | --- | ---: | --- |
| [01](streams/01.jsonl), [02](streams/02.jsonl), [03](streams/03.jsonl) | `read_file` | 3 | Successful reads with empty display output |
| [04](streams/04.jsonl), [05](streams/05.jsonl) | `list_directory → read_file` | 2 | Two calls in order, no usable observations |
| [06](streams/06.jsonl) | `read_file` | 1 | Missing file, followed by a successful CLI result |
| [07](streams/07.jsonl) | No tools | 1 | Explicit zero tool calls |

## What this test established

Gemini CLI emitted 44 events across seven invocations. The original row
importer mistook 22 events for requests and found zero workflows. The
stream importer reconstructs seven requests in seven sessions. It groups
four single reads and two list-then-read requests. It leaves the request
without tools outside both groups.

Look at [06](streams/06.jsonl). The agent reported the missing file to the
user and completed successfully. The tool reported an error. We keep the
attempt in the workload count, mark its outcome unknown and surface a
warning. Deciding whether that answer solved the task needs independent
evidence.

The export contains 3,600 input and 141 output tokens supplied by the
scripted responses. The recorded invocation durations have a median of
36 ms and p95 of 45 ms. These timings describe a local test with a fake
model. The streams omit model-call counts, prices, permissions, policy
versions and usable successful tool outputs. **Zero requests qualify for
replay review. Savings cannot be estimated from this export.** A useful
next input would be an approved tool receipt and matching model usage
record for the same invocation.

## Capture provenance

We ran the unmodified Gemini CLI 0.62.0 with Node 22.13.0 in a fresh
temporary directory and an empty home, with telemetry and updates disabled.
We selected the CLI's built-in fake response generator using
`--fake-responses-non-strict` and captured `--output-format stream-json`
stdout separately for each headless prompt. The CLI ran the actual local
tools. The model label `gemini-2.5-flash` came from the CLI configuration.
No live model was called. This is a format compatibility test on a
synthetic workload. It gives no evidence about production frequency.

The only files under `handbook/` were `blue.txt`, `green.txt` and `red.txt`.
Each contained one line saying the delivery cutoff was Monday, Tuesday or
Wednesday, respectively. The fake generator requested the operations
shown in each stream and supplied the final assistant message. Each
successive response in a request reported 200, 260 or 320 input tokens
and 15 output tokens for a tool request or 3 for a final answer. The
only edit to stdout removed the temporary working directory prefix from
the error in 06. Session IDs and timestamps are from these test runs.

The [regression tests](../../experiment_tests/test_profile_gemini.py) verify
the captured counts, error handling, partial streams and metadata mode.
See the [import guide](../../docs/PROFILER.md#gemini-cli-stream-json) to
try your own approved exports.
