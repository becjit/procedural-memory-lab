"""Frozen supervised sentence encoder. Inference is CPU-only and has no dependencies."""

import json
import math
import re
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path
from typing import Protocol

DATA = Path(__file__).parent / "data"
MODEL = DATA / "encoder.json"
MODEL_HASH = "793f24886ce7188c2b32383dd7aa13f0694d52005e7a378f958a8073ef1eb8e4"
TOP_K = 2
MIN_SIMILARITY = 0.50


def tokens(text: str) -> list[str]:
    return re.findall("[a-z]+", re.sub(r"#w[0-9]+", "", text.lower()))


class Encoder(Protocol):
    def encode(self, text: str) -> Sequence[float]: ...


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


class CPUEncoder:
    def __init__(self):
        raw = MODEL.read_bytes()
        if sha256(raw).hexdigest() != MODEL_HASH:
            raise ValueError("unexpected embedding weights")
        model = json.loads(raw)
        self.words = model["words"]
        self.projection = model["projection"]

    def encode(self, text: str) -> list[float]:
        vectors = [self.words[w] for w in tokens(text) if w in self.words]
        if not vectors:
            return [0.0] * len(self.projection)
        mean = [sum(col) / len(vectors) for col in zip(*vectors, strict=True)]
        features = [math.tanh(dot(weights, mean)) for weights in self.projection]
        norm = math.sqrt(dot(features, features))
        return [x / norm for x in features]


class Index:
    def __init__(self, encoder: Encoder, descriptions: dict[str, str]):
        self.encoder = encoder
        self.vectors = {key: encoder.encode(text) for key, text in descriptions.items()}

    def search(self, text: str) -> dict[str, float]:
        query = self.encoder.encode(text)
        scores = {key: dot(query, vector) for key, vector in self.vectors.items()}
        if not all(math.isfinite(x) and abs(x) <= 1.00001 for x in scores.values()):
            raise ValueError("invalid cosine")
        top = sorted(scores, key=lambda key: (-scores[key], key))[:TOP_K]
        return {key: scores[key] for key in top}
