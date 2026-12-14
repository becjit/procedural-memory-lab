import json
from hashlib import sha256

from .retrieval import DATA

PINS = {
    "development": "56688c0c3ee234a02c917c3561e946a3d2e13d1be6aa37dd83b6e8f3b61b8830",
    "heldout": "634ddd940033b4311b4ca42223138bab4249283a26d608d38c467ac70c7efb7c",
}


def load(split):
    raw = (DATA / f"{split}.json").read_bytes()
    if sha256(raw).hexdigest() != PINS[split]:
        raise ValueError("frozen split changed")
    return json.loads(raw)
