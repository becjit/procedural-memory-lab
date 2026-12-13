# Opus 5.5 canary

This is a single paid-run plan for the existing synthetic, read-only retail
simulator. Live inference requires explicit approval. The rehearsal uses mock
model replies and the real V3 CPU path. It cannot establish Opus performance
or official τ-bench success.

## Offline commands

Run from the project root on Python 3.11. The full test target uses the
existing test requirements. No extra SDK or network access is required.

```sh
make test-canary
python3.11 -m canary preflight
python3.11 -m canary rehearse
```

Preflight verifies the frozen source, model weights, pilot configuration
and evaluation data against [pins](../canary/pins.json). It compares starting
states, checks simulator isolation, exercises the CPU worker in a throwaway
session and reports the budget and credential format. It never contacts
Anthropic. The one-shot live entry point repeats those checks.

The canary accepts `ANTHROPIC_API_KEY` from the shell or, if absent, a
literal entry of that name in the repository root's local `.env`. Put only the
key value after the equals sign, optionally quoted. Do not put credentials
in TOML, shell commands, chat, logs or source control. The loader does not
execute shell syntax or export variables. A local format check cannot verify
credit, model access or connectivity.

## Frozen comparison

Task 11 covers a return eligibility question followed by an unsupported refund
request. Task 25 covers status followed by a tracking lookup. Each runs first
through the LLM-only path and then through V3 with LLM fallback. Both start
from fresh identical snapshots. Labels enter only after the task. Jev is
disabled. No original pilot settings or fixture files are edited.

Both paths use [Claude Opus 5.5](https://platform.claude.com/docs/en/models/opus-5-5/overview)
(`claude-opus-5-5`), standard service, low effort, a 30-second HTTP timeout,
two steps per turn and zero retries. The response parser discards thinking
blocks and accepts only the final JSON action. The pilot validates all tool
reads. The canary stops on transport, usage, validation or execution failures
and unexpected state changes. A graded incorrect answer is still recorded.

| Limit | One message | One task across both modes | Entire run |
| --- | ---: | ---: | ---: |
| Inference calls | 1 | 8 | 16 |
| Reserved input tokens | 4,096 | 32,768 | 65,536 |
| Maximum output tokens | 1,024 | 8,192 | 16,384 |

Each mode gets at most four inference calls per task. The live transport
performs one [free token count](https://platform.claude.com/docs/en/build-with-claude/token-counting)
per attempted message. It rejects payloads larger than 2,048 bytes or counts
above 2,048 input tokens. Counts are estimates, so the reservation includes
additional headroom. Usage outside the reservation, nonstandard service or
unexpected cache activity stops dispatch.

The hard application limit is **$5 total** across tasks and modes.
[Standard list prices](https://platform.claude.com/docs/en/about-claude/pricing)
checked on 2026-12-13 are $4 per million input tokens and $20 per million
output tokens. Every attempt reserves 36,864 microdollars before network I/O.
Even 16 full reservations total $0.589824. Reservations are never recycled.
This enforces a local spend ceiling under the pinned rates. It cannot impose
an account-wide billing limit. Recheck rates before approving a later run.

## Live command for use only after approval

```sh
python3.11 -m canary live --allow-paid-api --approve-live-usd 5
```

Both flags are required. The ordinary pilot CLI has different limits and
must not be substituted for this command. The live directory is fixed at
`artifacts/opus-55-canary-v1-live/`. Atomic directory creation blocks a
second start, including after a timeout or crash. Preserve the directory.
If a dispatch has no matching completion, reconcile it with provider records
before any further approval. No automatic restart or replay is supported.

## Evidence

Rehearsals write to separate `artifacts/opus-55-dry-*/` directories.
`events.jsonl` is flushed and synced before each request and after responses.
It records reservations, count checks, dispatches, usage, timings and errors.
`traces.jsonl` includes task success, routing decisions, fallback behavior,
tool receipts, per-attempt usage and latency. `metrics.json` and `metrics.csv`
aggregate by mode. Task latency includes count calls, local execution and
journal overhead. `failures.json`, `config.json` and `budget.json` record the
remaining diagnostics, hashes and cumulative spending.

For this adapter `api_cost_usd` is an estimate computed from returned usage
and pinned rates. `billed_usd` stays null without an invoice. A failed request
with unknown usage leaves its reservation unresolved. Mock usage and costs
remain null. Reserved tokens and dollars never represent measured spend.
