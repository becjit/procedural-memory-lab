# Do account lookups generalize to unfamiliar customers?

**The same rule matched 90 of 99 proposed reads (90.9%) with no shared
customers or order references.** After an identity lookup returned a single
user ID, the rule proposed calling `get_user_details` with that ID. In all
nine disagreements the recorded agent went straight to an order. The
disagreements came from two of the 14 held-out customers.

[Open the report](report.html) · [Comparison CSV](identity.csv) ·
[Full counts](study.json) · [Partition manifest](split.json) ·
[Original Part 3D results](../part-3d-qwen/README.md)

## What changed

We kept the original results and used the same 342 simulated retail
executions. We first divided the original 34 held-out tasks according to
whether discovery contained the customer. Then we regrouped all 114 tasks
so neither customers nor order references crossed partitions.

| Evaluation | Test tasks | Customers | Lookup errors | Exact tool and arguments | Agreement |
|---|---:|---:|---:|---:|---:|
| Original, all | 34 | 26 | 21 | 92/98 | 93.9% |
| ↳ Familiar customers | 25 | 17 | 15 | 67/73 | 91.8% |
| ↳ Unseen customers | 9 | 9 | 6 | 25/25 | 100% |
| Regrouped, all customers unseen | 34 | 14 | 25 | 90/99 | 90.9% |

The middle rows divide the first. The regrouped test set shares 12 task
IDs with the original test set. Only the discovery partition for each
evaluation determines familiarity. The results are retrospective and the
difference of about three percentage points cannot be attributed to
customer overlap alone. The case mix also changed.

Lookup errors yielded no proposal. The 99 proposals include repeated
trials for the same customers. Giving each of the 14 customers equal weight
yields 95.2% agreement. Only 58 of the 90 matching reads occurred in
executions that received positive final reward. The final reward evaluates
the whole task and cannot determine whether a particular read was warranted.

## Cross-checks

The original audit counted only identifiers passed to detail tools. It
found 16 of 25 user IDs and 44 of 63 order IDs shared. The broader audit
includes identity results, tool arguments, returned records, order lists
and order references in messages. That finds one more held-out account
and counts orders even if nobody opened them. References may include
example or mistaken order numbers.

| Evidence | Discovery | Held out | Shared |
|---|---:|---:|---:|
| Original tasks, broader customer audit | 44 | 26 | 17 |
| Original tasks, broader order audit | 144 | 75 | 53 |
| Regrouped customers | 39 | 14 | 0 |
| Regrouped order references | 121 | 45 | 0 |

The handwritten identifier rules were unchanged. With the regrouped split,
the single-order rule matched 14 of 15 proposals. The single-product rule
matched only 4 of 108. An unambiguous identifier does not establish the need
for a read.

We refit the three frequency rules on the regrouped discovery tasks. Of
847 held-out next actions, the global rule matched 313 (37.0%), the last-tool
rule matched 565 (66.7%), and the context rule matched 578 (68.2%). These
figures score action labels alone. The context rule improved nine tasks
and hurt nine compared with the last-tool rule.

## Decision

Take the identity-to-account pattern into isolated replay. Include scenarios
where the customer supplies an order number, identity resolution fails, or
account access is denied. Compare against a conventional authorized lookup.
Measure unnecessary reads, task completion and total cost. This analysis
establishes neither permission nor savings. The recorded agent may itself
have made unnecessary reads.

## Reproduce

Follow the [customer evaluation guide](../../docs/PROFILER.md#customer-independent-evaluation)
for the input files and split algorithm. From the repository root, run

```sh
./pm-lab customers-retail artifacts/qwen-retail \
  --split reports/part-3d-customers/split.json --output artifacts/customer-check
for file in study.json identity.csv split.json report.html; do
  cmp "reports/part-3d-customers/$file" "artifacts/customer-check/$file" || exit 1
done
```
