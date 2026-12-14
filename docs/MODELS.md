# Reproduce the benchmark or swap a model

The published Part 2 code and results are pinned to the `part-2` tag.
The configurable runner lives in `experiment/`. It reuses the existing
tracking simulator, original isolated worker, builder contract, frozen splits,
threshold calibration and paired turn runner. It writes only to a new run
directory. Use Python 3.11 on macOS or Linux.

## First run

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-test.txt -r requirements-experiment.txt
make test-experiment
make demo
```

The demo builds a mock candidate from the saved synthetic Opus trace, checks
it with 17 independent validation cases, calibrates on the development
split and compares four strategies across 100 held-out requests. It needs
no key, network access or model download after installation. The lexical
embedding mock is only for testing. To reproduce the original published
report including the Part 2 cost scenario, follow [Part 2](SEMANTIC.md#reproduce).

## Select an adapter

Copy a [configuration](../configs/) to `configs/your-name.local.yaml` for
private edits. The file selects three independent roles.

| Role | Options |
|---|---|
| `embedding` | `mock`, `huggingface`, `sentence_transformers`, `openai` |
| `llm` | `mock`, `anthropic`, `openai` |
| `builder` | `registered` for the existing validated v2 artifact, `mock`, `anthropic`, `openai` |

The LLM is shared across baseline and fallback calls. A builder receives
only the source request, action, observation and answer. If selected, it
runs once before serving and produces a validated candidate inside the
run directory. Experimental candidates are never promoted to the shared
registry. Change one role at a time for a controlled comparison.

The following command validates YAML and displays destinations and required
key names. It does not load weights, test credentials or contact a service.

```sh
python -m experiment --config configs/openai.yaml --preflight
```

## Pinned local weights

For the verified BGE comparison, use the environment from the first run.

```sh
python -m pip install -r requirements-semantic.txt
python -c 'from huggingface_hub import snapshot_download; snapshot_download("BAAI/bge-small-en-v1.5", revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", allow_patterns=["*.json","vocab.txt","model.safetensors"], token=False)'
python -m experiment --config configs/bge.yaml
```

The [Qwen sample](../configs/qwen.yaml) and [Sentence Transformers sample](../configs/sentence-transformers.yaml)
need a separate environment with `requirements-optional-models.txt` because
[Qwen3 requires newer Transformers](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3).
Download the chosen model once using the name and exact revision in its YAML.

```sh
python3.11 -m venv .venv-optional
source .venv-optional/bin/activate
python -m pip install -r requirements-optional-models.txt
python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3-Embedding-0.6B", revision="97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3", allow_patterns=["*.json","*.txt","*.safetensors"], token=False)'
python -m experiment --config configs/qwen.yaml
```

Use a trusted model with safetensors weights. The runner uses local caches
and disables repository-provided Python code. The Transformers adapter
supports `cls`, masked `mean` and `last` pooling on single inputs truncated
to 128 tokens. Choose the pooling recommended by the model author.
Sentence Transformers uses the model's own pooling. An optional `prefix`
applies to both queries and examples. Set `device` to `cpu`, `cuda` or
`mps`. The experiment uses in-memory exact search and recalibrates every
run, including after an encoder change. Calibration stops if it cannot
find thresholds with zero development false accepts and at least one hit.

## Local compatible servers

For a server you already run, set its loopback `base_url` (including
`/v1`) and model IDs in a copy of [local.yaml](../configs/local.yaml).
Local endpoints receive no API key. Only use this option for zero-cost
local inference, never a proxy to paid APIs.

```sh
python -m experiment --config configs/local.yaml --allow-local-api
```

The compatible chat adapter sends a system and user message to
`/chat/completions` and expects one plain JSON object in the assistant
text. It uses `max_completion_tokens` by default. Set `token_field: max_tokens`
for servers that use that parameter. The embedding adapter calls
`/embeddings` with one string per request. Both require the response model
name and token usage. No tool is executed outside the local simulator.
Models that omit usage, require a different protocol or cannot follow
the JSON action contract need a different adapter.

## Hosted inference requires separate approval

The [Anthropic](../configs/anthropic.yaml) and [OpenAI](../configs/openai.yaml)
samples are two-case smoke configurations. Each uses only the first two
held-out cases. Do not interpret that prefix as a representative sample.
Omit `limit` for the full 100 requests after reviewing costs.

Set credentials only in the shell environment. See [.env.example](../.env.example).
This CLI does not source `.env`. The default hosts use `ANTHROPIC_API_KEY`
and `OPENAI_API_KEY`. A custom OpenAI-compatible HTTPS `base_url` uses
`COMPAT_API_KEY` exclusively. Review the destination before approving.
An embedding service sees normalized examples and queries. Chat providers
receive synthetic requests and tool observations. The optional builder
receives the historical synthetic example. Never include secrets in YAML.

The following commands **can spend money**. Use one only after explicit
approval, checking the current model access, endpoint and rates.

```sh
python -m experiment --config configs/openai.yaml --allow-paid-api --approve-live-usd 0.10
python -m experiment --config configs/anthropic.yaml --allow-paid-api --approve-live-usd 1
```

`max_usd` is a run-wide estimate cap under the configured input and output
prices in USD per million tokens. The approval must match it. `max_calls`
bounds all HTTP calls, including indexing, calibration and construction.
Mixed local and hosted configurations need both kinds of permission. The
ledger reserves room for 4,096 input tokens plus the output ceiling before
each request, rejects bodies over 3,584 bytes, then charges returned usage.
It has a 30-second transport timeout and no retries. The byte check is a
conservative local bound, not a provider token guarantee. It cannot enforce
account billing, special rates or external server charges. Pricing examples
are drawn from [OpenAI chat](https://developers.openai.com/api/docs/models/gpt-4.1-mini),
[OpenAI embeddings](https://developers.openai.com/api/docs/models/text-embedding-3-small)
and [Anthropic](https://platform.claude.com/docs/en/about-claude/pricing).
A timeout or uncertain usage stops the run. Inspect `events.jsonl` before
considering another run. Any new invocation can incur a new charge.

## Interpret results

Each run creates a fresh `artifacts/experiment-*` directory unless you supply
a new `--output` path. The configuration records requested models, source
hashes, frozen inputs and prices. Calibration records the selected thresholds
and setup costs in seconds. The journal records API reservations, actual
returned model identifiers, token usage, time and estimated charges by role.
`traces.jsonl` separates local executions, fallback calls and unexpected
reads. `budget.json` distinguishes estimated cost from unavailable invoices.
`metrics.json` and `metrics.csv` compare the tools-only, legacy, keyword and
semantic paths using p50/p95 turn latency, recall, errors and cost per success.

The numerator includes all charged attempts plus measured time priced at
`usd_per_hour` (default zero). Setup, indexing, calibration and any new
construction are assigned once to the semantic path. The registered v2
artifact's prior build cost is sunk. The denominator includes correct
abstentions. Local encoder tokens are reported separately when available.
Mock calls cost zero in this runner. A zero estimate with mocks and no
compute price says nothing about real savings.

Verified locally with mocks and BGE on CPU. The configurable Anthropic
and OpenAI-compatible adapters have simulated transport tests only.
Qwen, Sentence Transformers, accelerator devices and live servers remain
unverified. The historical Opus evidence remains available in [Part 1](LEARNING.md).
