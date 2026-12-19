# Part 3D · Which retail reads are predictable?

**One candidate merits a replay.** Following an identity lookup, a rule
that copied the returned user ID into an account lookup matched 92 of 98
held-out decisions. In the other six, the agent went directly to an order.
A rule that fetched product details whenever an order contained one distinct
product matched only 6 of 66 proposals. The identifier alone says little about
whether the customer needs that information.

[HTML report](report.html) · [All ten pairs](pairs.csv) · [Metrics](study.json) ·
[Input hashes and task partitions](split.json) · [Method](../../docs/PROFILER.md#part-3d--retail-next-actions)

## What was measured

We analyzed three local trial files from the
[Qwen3.5-9B retail baseline](https://huggingface.co/datasets/KermitCO/qwen3.5-9B-tau2bench-retail-baseline-traces).
Each covered 114 simulated tasks once. The recorded rewards indicate 246
successful executions and 96 failures. We included both. All 2,547 individual
tool calls had matching observations. We executed no tools from these traces
and performed no inference.

We grouped trials by task before scoring. The discovery set has 80 tasks
and 240 executions. The held-out set has 34 tasks and 102 executions.
A decision is the assistant action immediately following an observed tool
result without an intervening user turn. A reply without a call is an action.
The 718 held-out decisions are correlated within tasks.

| Rule fit on discovery | Correct next actions | Per decision | Mean across 34 tasks |
|---|---:|---:|---:|
| Always predict the most frequent action | 211/718 | 29.4% | 29.2% |
| Use the last tool | 480/718 | 66.9% | 67.2% |
| Also use the previous tool, tool result status and availability of a single ID | 490/718 | 68.2% | 68.1% |

The extra context corrected 21 predictions and introduced 11 errors.
It improved eight tasks, hurt three and tied on 23. The gain of 1.39
percentage points is small. Keep the last-tool rule as a baseline for future
work. None of these accuracy figures measures safe substitution.

## What the arguments add

The table below uses separate handwritten rules for passing identifiers
between tools. These rules can abstain. A match requires both the same
tool and the complete argument object.

| Starting observation | Held-out starts | Proposed next read | Proposals | Exact matches | Distinct tasks with a match |
|---|---:|---|---:|---:|---:|
| Name and ZIP lookup | 85 | Account | 85 | 79 | 27 |
| Email lookup | 13 | Account | 13 | 13 | 5 |
| Account details | 98 | Only order | 18 | 16 | 6 |
| Order details | 225 | Only distinct product | 66 | 6 | 2 |

These counts exclude errors on the starting call. The identity lookups
also generated 21 errors. After account retrieval, the agent requested
order details 89 times out of 98, but a unique order ID was available
only 18 times. Predicting the tool name leaves most of that selection
problem unresolved.

### Follow-up checks

We added descriptive checks after the first run and verified the original
scores and rankings stayed identical. The task split preserves repeated
customer records across different scenarios. Of 25 distinct held-out user
IDs in account reads, 16 also occurred in discovery. For order reads, 44
of 63 order IDs overlapped. No predictor used the actual ID values for
training. The argument rules copied values from the current result. A
future evaluation should reserve entire accounts and their related orders.

Of the 92 exact account matches across 32 tasks, 66 occurred in executions
with positive final reward. All 92 responses had token usage and no
non-whitespace text alongside the tool call. They accounted for 500,087
prompt tokens and 7,731 completion tokens in the export. Prompt tokens
include prior context. Costs, cache effects, overhead, downstream changes
and avoidable tokens remain unknown. The analysis measures agreement with
a recorded agent. A match cannot establish necessity, authorization or
correctness.

## Review of the ten leading pairs

We inspected discovery examples and alternatives in trial 1. Numbers below
refer to task ID and one-based assistant position. The review is qualitative.
None of the traces establishes a trusted authorization contract for replay.

| Rank | Read sequence | Evidence and decision |
|---:|---|---|
| 1 | Account → order | In 18/5 the account contained two orders. In 112/5 the agent asked for more information before opening an order. Require a clear target. |
| 2 | Order → order | In 18/6–7 the agent inspected two different orders while locating a chair. The repeated tool name hides distinct records. Avoid blindly scanning the account. |
| 3 | Name and ZIP → account | In 18/4 the customer wanted a chair exchange without an order number. In 44/4 an order number was already available and the agent opened the order directly. Test a gated lookup. |
| 4 | Order → product | In 18/7 the next product belonged to the earlier order, not the order just read. Reject automatic expansion based on the last result. |
| 5 | Email → account | In 90/3 the customer asked about a purchased camera. In 80/3 a shirt exchange already identified the order. Include both paths in the same replay as rank 3. |
| 6 | Product → product | In 111/9 the customer wanted changes to a laptop and a watch. These were separate items and the run failed. No general rule follows from repetition. |
| 7 | Product → order | In 42/16 an earlier address change preceded the puzzle request. Rechecking an order after a change may be useful. Preserve state freshness. |
| 8 | Product → account | In 44/6 the customer asked for a cheaper lamp and a price adjustment. No held-out occurrence supported this sequence. Defer. |
| 9 | Name and ZIP → order | In 44/4 the customer supplied an order number. A user ID alone cannot identify the correct order or grant access. Keep as a counterexample to rank 3. |
| 10 | Account → product list | In 2/5 the customer asked about shirt options and returns. This branch depends on the catalog question. Keep it separate from order selection. |

## Next experiment

Compare the existing agent with a conventional tool that combines identity
resolution and an explicitly authorized account read. Require an active
account-related intent and preserve cases that need clarification or only an
order. Test with independent account groups and denied access. Grade
unnecessary reads, end-to-end outcomes and total cost per success before
considering any promotion. If the conventional tool suffices, there is no
case here for a generated procedure.

## Reproduce

From the repository root, run `sh tools/retail_study.sh` to download any
missing public files and generate a report. With the files in place, verify
the exact snapshot offline using a new output path.

```sh
./pm-lab subflows-retail artifacts/qwen-retail \
  --split reports/part-3d-qwen/split.json --output artifacts/retail-check
for file in study.json pairs.csv split.json report.html; do
  cmp "reports/part-3d-qwen/$file" "artifacts/retail-check/$file" || exit 1
done
```

The saved hashes identify the local files used for this analysis. No external
signature verification or independent benchmark grading was performed.
