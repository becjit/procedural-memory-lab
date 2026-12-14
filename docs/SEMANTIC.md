# Part 2 · Finding the right procedure

A customer asks “gimme the tracking # for #W7300001”. The [Part 1 procedure](../procedures/generated/tracking_lookup/v2/procedure.py)
can retrieve the answer. The Part 1 router scores its description at 0.337,
below the 0.50 cutoff. Even a lower cutoff would leave the old wording check.

In the [separate regression probe](../reports/part-2-bge/example.json), the new
router recognizes the ID, normalizes the wording, and scores the tracking
example at 0.955 against a nearest competing intent at 0.927. Authorization
and the order read succeed. The existing isolated worker returns `T-715`
with no fallback. This known example helped motivate the design and is
excluded from the 100-request result.

## What we tested

This is a single-capability synthetic experiment. Each request either asks
for one authorized tracking reference or should leave that workflow. A
correct abstention counts as success for the latter. A general customer
support agent would still have to handle the other intent.

| Strategy | Correct local lookups / 55 | Incorrect local executions / 45 | Fallback requests | Successes incl. mock / 100 | p50 / p95 ms |
|---|---:|---:|---:|---:|---:|
| Mock agent with tool | — | — | — | 86 | 0.12 / 0.25 |
| Original wording rule | 0 | 0 | 100 | 86 | 0.11 / 0.20 |
| Normalized keywords | 51 | 1 | 48 | 95 | 0.06 / 0.13 |
| BGE + generated procedure | 48 | 0 | 52 | 97 | 11.91 / 54.38 |

**The keyword workflow covered more eligible requests.** The semantic
procedure succeeded on three cases it missed, including “I need the code
that lets me follow shipment #W9100047.” Six cases went the other way.
BGE rejected five eligible phrasings on the score margin and two on the
absolute threshold. It handled 20/25 ordinary, 14/15 informal and 14/15
noisy or indirect requests locally. The keyword rules also handle the
original “gimme” example. Its recovery cannot be attributed to embeddings alone.

**The fallback still matters.** In case `910-075`, “How do I use a tracking
ID for #W9100075?”, the customer wanted instructions. Keywords triggered
a lookup. The semantic router abstained, then the shared mock agent also
looked up the number. All four paths made one unnecessary read on this
case. None read an unauthorized order. The 15 access controls include three
each for mismatched ownership, unverified identity, denied scope, stale
policy and missing records. A small synthetic suite cannot establish a
production error rate. The original outputs are preserved for audit.

[Summary CSV](../reports/part-2-bge/metrics.csv) ·
[Group metrics](../reports/part-2-bge/metrics.json) ·
[All decisions](../reports/part-2-bge/traces.jsonl) ·
[Model, thresholds and hashes](../reports/part-2-bge/config.json)

## Method

1. Load the previously registered v2 bundle through [Part 1 integrity checks](../learning/pipeline.py).
   No new learning, fine-tuning or registration occurs during serving. The
   original pilot, canary and procedures are unchanged.
2. [Normalize](../semantic/retrieval.py) one explicit order ID, common
   abbreviations and spelling variations. Veto mixed, negated or write
   requests conservatively. A request must identify a requested output
   such as a number, code or reference. These are hand-designed checks.
3. Embed the normalized request and [multiple positive and competing examples](../semantic/data/examples.json)
   with [BGE-small-en-v1.5 at the pinned revision](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a).
   Use normalized CLS vectors and exact cosine search in memory. Compare
   the best tracking example to the best of status, other reads and
   unsupported actions. Scores are similarities, not probabilities.
4. [Calibrate](../semantic/retrieval.py) using only the [40 development cases](../semantic/data/development.json).
   Five access cases are excluded from language calibration, nine requests
   fail the initial guards, and 26 receive scores. Search minimum scores
   from 0.50 through 1.00 by 0.02 and margins from 0.005 through 0.20 by
   0.005. Maximize hits with zero development false accepts, breaking ties
   toward higher margin then higher score. BGE selected a score ≥ 0.82 and
   a lead > 0.01 with 17/18 eligible hits. Save the configuration before
   evaluating [100 held-out cases](../semantic/data/heldout.json). Both
   files are hash-pinned. The prompts were authored for this experiment,
   with separate order IDs and wording, not sampled from live customers.
5. [Authorize](../semantic/serving.py) every attempted tool read independently
   of the semantic score. Check the tool, exact arguments, permission,
   policy, identity, ownership, read scope, state and output schema. The
   new simulator shares this permission boundary across strategies. The
   narrow old regex is used only for the wording baseline. The BGE route
   uses the existing isolated interpreter. Conventional rules read the
   same validated tool result directly.
6. [Run paired sessions](../semantic/benchmark.py) from identical snapshots.
   All four strategies use the same deterministic mock when a model is
   needed. It looks for a literal tracking token and calls the tool after
   the common guards. The legacy row isolates the old wording rule. Only
   the separate example invokes the full original v2 router. Scores and
   group labels are kept out of the simulated tool's authorization checks.

### Timing and costs

The Mac CPU run measured per-request time from the shared turn runner,
including routing, tool access, worker startup and mock fallback. It excludes
model loading, calibration, environment creation and reporting. The two
strategies have different execution overhead. BGE's 48 direct successes
had p50/p95 of 49.53/58.09 ms including the isolated worker. The benchmark
process peaked at about 494 MiB RSS. Child CPU and memory are excluded from
process counters. Setup and calibration took about 0.94 s excluding model load.

Part 2 made zero remote calls and spent $0 on APIs. Local hardware, energy
and live fallback latency were not priced. `scenario_usd` multiplies each
mock call by $0.001504, the mean estimated API charge across the two original
Task 25 calls. It adds measured turn time at `--usd-per-hour` (default zero)
and assigns the full historical $0.002868 estimated v2 build charge to the
semantic arm once. Subgroup projections exclude that one-time charge.
The resulting illustrative cost per successful task was $0.001161 for BGE
versus $0.000997 for normalized rules. Mock call lengths and behavior can
differ substantially from Opus. These figures cannot establish real savings.
A live comparison on fresh prompts would require separate approval.

## Reproduce

Use Python 3.11. Start with the pinned test dependencies. The lexical backend
is a CI substitute and requires no model weights. For the real run, install
the model dependencies and fetch the public snapshot once.

```sh
python3.11 -m pip install -r requirements-test.txt -r requirements-semantic.txt
python3.11 -c 'from huggingface_hub import snapshot_download; snapshot_download("BAAI/bge-small-en-v1.5", revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", allow_patterns=["*.json","vocab.txt","model.safetensors"], token=False)'
make test-semantic
python3.11 -m semantic --request 'gimme the tracking # for  #W7300001'
make semantic-benchmark
```

The model loader reads the local cache only. No API key is needed. Reports
go to a new timestamped directory under `artifacts/`. Set `--output DIR` for a
new explicit destination. `--request` uses the two historical demo orders
`#W7300001` and `#W7300002`. The measured run used CPU. The optional
`--device mps` and `--device cuda` paths remain unverified.

```sh
python3.11 -m semantic --model lexical
make docker-semantic
```

Docker reuses the existing learning image, mounts only the semantic package
and the validated procedure as read-only inputs, and runs the lexical smoke
test without networking. On 14 December 2026 `make docker-semantic` built and
ran from a fresh clone with Docker 27.5.1 on Apple silicon. A clean native BGE
replay reproduced all 400 decisions, answers, fallbacks and grades. Timings vary.
