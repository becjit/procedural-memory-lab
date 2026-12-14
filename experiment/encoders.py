"""Local model adapters use cached, revision-pinned weights only."""

import os
from time import perf_counter

from semantic.encoders import Lexical, normalize

from .providers import request


class Embedding:
    def __init__(self, adapter, ledger):
        self.spec, self.ledger = adapter, ledger
        self.calls = self.tokens = 0
        self.elapsed = 0
        self.dimension = None
        self.versions = {}
        if adapter.provider == "mock":
            self.model = Lexical()
        elif adapter.provider != "openai":
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            import torch
            import transformers

            self.torch = torch
            self.versions = {"torch": torch.__version__, "transformers": transformers.__version__}
            if adapter.device == "cpu":
                torch.set_num_threads(2)
            kwargs = {
                "revision": adapter.revision,
                "local_files_only": True,
                "trust_remote_code": False,
            }
            if adapter.provider == "sentence_transformers":
                import sentence_transformers as st

                self.versions["sentence_transformers"] = st.__version__
                self.model = st.SentenceTransformer(
                    adapter.model,
                    device=adapter.device,
                    model_kwargs={"use_safetensors": True},
                    **kwargs,
                )
            else:
                self.tokenizer = transformers.AutoTokenizer.from_pretrained(adapter.model, **kwargs)
                self.model = (
                    transformers.AutoModel.from_pretrained(
                        adapter.model, use_safetensors=True, **kwargs
                    )
                    .to(adapter.device)
                    .eval()
                )

    def encode(self, text):
        start = perf_counter()
        a = self.spec
        text = a.prefix + text
        if a.provider == "mock":
            vector = self.model.encode(text)
        elif a.provider == "openai":
            vector, usage, _ = request(self.ledger, a, "embedding", text)
            self.tokens += usage.input_tokens
        elif a.provider == "sentence_transformers":
            vector = self.model.encode(
                text, normalize_embeddings=True, show_progress_bar=False
            ).tolist()
            self.tokens = None
        else:
            inputs = self.tokenizer(text, return_tensors="pt", max_length=128, truncation=True).to(
                a.device
            )
            self.tokens += int(inputs.attention_mask.sum())
            with self.torch.inference_mode():
                states = self.model(**inputs).last_hidden_state[0]
                if a.pooling == "mean":
                    states = states[inputs.attention_mask[0].bool()].mean(0)
                else:
                    states = states[0 if a.pooling == "cls" else -1]
                vector = states.float().cpu().tolist()
        self.calls += 1
        self.elapsed += perf_counter() - start
        if not vector or len(vector) != (self.dimension or len(vector)):
            raise ValueError("inconsistent embedding dimensions")
        self.dimension = len(vector)
        return normalize(vector)

    def stats(self):
        return {
            "versions": self.versions,
            "dimensions": self.dimension,
            "calls": self.calls,
            "input_tokens": self.tokens if self.spec.provider != "mock" else None,
            "latency_ms": 1000 * self.elapsed,
        }
