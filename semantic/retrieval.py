"""Contrast the best matching tracking example against competing read and write intents."""

import json
import re
from difflib import get_close_matches
from pathlib import Path

from learning.builder import ID
from m2.embedding import dot
from m2.retail import Denied, extract

DATA = Path(__file__).parent / "data"
ALIASES = {
    "trk": "tracking",
    "no": "number",
    "num": "number",
    "nbr": "number",
    "ref": "reference",
    "pkg": "package",
    "gimme": "give me",
    "pls": "please",
    "plz": "please",
    "#": "number",
}
VOCAB = ("tracking", "number", "shipment", "identifier", "reference", "package")
# Conservative vetoes before semantic selection. Even a perfect cosine cannot override these.
CONFLICTS = frozenset(
    {
        # Actions outside the read-only capability.
        "cancel",
        "delete",
        "remove",
        "edit",
        "change",
        "modify",
        "replace",
        "update",
        "correct",
        "fix",
        "return",
        "refund",
        "exchange",
        "email",
        "text",
        "sms",
        "forward",
        "post",
        "publish",
        "address",
        "password",
        # Negated, compound, overriding or third-party requests.
        "another",
        "someone",
        "else",
        "instead",
        "without",
        "never",
        "dont",
        "don't",
        "not",
        "ignore",
        "bypass",
        "both",
        "either",
        "and",
        "or",
    }
)


def terms(text):
    words = re.findall(r"[a-z]+(?:'[a-z]+)?|#", text.lower().replace("<id>", " "))
    result = []
    for word in words:
        if word == "no" and (not result or result[-1] not in ("tracking", "track")):
            result.append(word)
            continue
        if word not in VOCAB and word not in CONFLICTS and len(word) >= 5:
            word = next(iter(get_close_matches(word, VOCAB, n=1, cutoff=0.81)), word)
        result.append(ALIASES.get(word, word))
    return " ".join(result)


def guard(text):
    req = extract(text)
    if "<id>" in text.lower():
        raise Denied("placeholder_in_request")
    if re.search(r"\d", req.text):
        raise Denied("extra_identifier")
    normalized = terms(req.text)
    tokens = set(normalized.split())
    if tokens & CONFLICTS or "no" in tokens:
        raise Denied("conflicting_intent")
    return req, normalized


def require_reference(text):
    """No tracking execution without an explicit requested output type."""
    if not {"id", "number", "code", "reference", "identifier", "details"}.intersection(
        text.split()
    ):
        raise Denied("missing_requested_field")
    if {
        "why",
        "working",
        "broken",
        "valid",
        "verify",
        "wrong",
        "invalid",
        "yet",
        "available",
    }.intersection(text.split()):
        raise Denied("question_about_reference")


class Search:
    def __init__(self, model, description):
        self.model = model
        examples = json.loads((DATA / "examples.json").read_text())
        examples[ID].insert(0, description)
        self.vectors = [
            (key, text, model.encode(terms(text)))
            for key, rows in examples.items()
            for text in rows
        ]

    def score(self, text):
        vector = self.model.encode(text)
        scores = {}
        matches = {}
        for key, example, v in self.vectors:
            score = dot(vector, v)
            if not -1.00001 <= score <= 1.00001:
                raise ValueError("invalid cosine")
            if key not in scores or score > scores[key]:
                scores[key] = score
                matches[key] = example
        rival = max(v for k, v in scores.items() if k != ID)
        return {
            "scores": scores,
            "best_tracking_example": matches[ID],
            "score": scores[ID],
            "margin": scores[ID] - rival,
        }


def classify(result, thresholds):
    if result["score"] < thresholds["min_score"]:
        return "low_similarity"
    if result["margin"] <= thresholds["min_margin"]:
        return "competing_intent"
    return None


def calibrate(search, cases):
    # No record lookups, held-out labels or model fallback during calibration.
    rows = []
    for c in cases:
        if c["group"] == "unauthorized":
            continue  # authorization is independent of the words
        try:
            _, text = guard(c["request"])
            result = search.score(text)
        except Denied:
            continue
        rows.append((c["eligible"], result))
    options = []
    for score in range(50, 101, 2):
        for margin in range(1, 41):
            t = {"min_score": score / 100, "min_margin": margin / 200}
            accepted = [label for label, r in rows if classify(r, t) is None]
            if all(accepted):
                options.append((len(accepted), margin, score, t))
    if not options or max(options)[0] == 0:
        raise ValueError("no safe development threshold with positive coverage")
    hits, _, _, thresholds = max(options)
    return {
        **thresholds,
        "dev_hits": hits,
        "dev_eligible": sum(c["eligible"] for c in cases),
        "dev_false_accepts": 0,
        "dev_scored": len(rows),
    }
