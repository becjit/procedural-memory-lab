"""Compare offline runs, including candidate order. Accept floating-point roundoff."""

import argparse
import json
import math
from pathlib import Path


def traces(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in (path / "traces.jsonl").read_text().splitlines()]
    if not rows or any(r["remote_calls"] or r["provider_mode"] == "live_api" for r in rows):
        raise ValueError("expected a nonempty offline report")
    for row in rows:
        del row["route_latency_ms"], row["stages_ms"]
    return rows


def compare(reference: Path, other: Path) -> None:
    for filename in ("config.json", "dataset_manifest.json", "registry.json", "contracts.json"):
        if (reference / filename).read_bytes() != (other / filename).read_bytes():
            raise ValueError(f"mismatch in {filename}")
    expected = traces(reference)
    for left, right in zip(expected, traces(other), strict=True):
        a, b = left.pop("candidates"), right.pop("candidates")
        if (
            left != right
            or list(a) != list(b)
            or any(not math.isclose(a[k], b[k], abs_tol=1e-10) for k in a)
        ):
            raise ValueError(f"mismatch on {left['variant']} {left['case_id']}")
    print(f"Matched {len(expected)} offline traces against {reference}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("other", type=Path)
    args = parser.parse_args()
    compare(args.reference, args.other)
