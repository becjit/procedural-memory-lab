"""No implicit downloads. All adapters return local, normalized dense vectors."""

import hashlib
import math
import os
from typing import ClassVar

BGE = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"


def normalize(vector):
    size = math.hypot(*vector)
    if not math.isfinite(size):
        raise ValueError("invalid vector")
    return [x / size for x in vector] if size else vector


class Lexical:
    """Dependency-free hashed bag of words for regression tests only."""

    metadata: ClassVar = {"model": "lexical-ci", "revision": 1, "device": "cpu"}

    def encode(self, text):
        vector = [0] * 512
        for token in text.split():
            vector[int(hashlib.sha256(token.encode()).hexdigest()[:8], 16) % 512] += 1
        return normalize(vector)


class BGEEncoder:
    def __init__(self, device):
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import torch
        import transformers
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device
        if device == "cpu":
            torch.set_num_threads(2)
        kwargs = {"revision": REVISION, "local_files_only": True, "trust_remote_code": False}
        self.tokenizer = AutoTokenizer.from_pretrained(BGE, **kwargs)
        self.model = (
            AutoModel.from_pretrained(BGE, use_safetensors=True, **kwargs).to(device).eval()
        )
        self.metadata = {
            "model": BGE,
            "revision": REVISION,
            "device": device,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        }

    def encode(self, text):
        inputs = self.tokenizer(text, return_tensors="pt", max_length=128, truncation=True).to(
            self.device
        )
        with self.torch.inference_mode():
            vector = self.model(**inputs).last_hidden_state[0, 0].float().cpu().tolist()
        return normalize(vector)
