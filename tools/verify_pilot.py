"""Offline parity check for the three-mode frozen pilot."""

import argparse
import json
from pathlib import Path


def stable(value):
    if isinstance(value, dict):
        return {k: stable(v) for k, v in value.items() if not k.endswith("_ms")}
    if isinstance(value, list):
        return [stable(v) for v in value]
    if type(value) is float:
        return round(value, 9)
    return value


def read(path: Path):
    config = json.loads((path / "config.json").read_text())
    if config["llm"] != "mock" or config["jev"] != "mock":
        raise ValueError("expected an offline pilot")
    config.pop("python")
    config.pop("platform")
    rows = [json.loads(line) for line in (path / "traces.jsonl").read_text().splitlines()]
    pairs = {(r["task_id"], r["mode"]) for r in rows}
    expected = {
        (t["id"], mode)
        for t in config["manifest"]["tasks"]
        for mode in ("llm_only", "v3_fallback", "v4_fallback")
    }
    if len(rows) != 30 or pairs != expected:
        raise ValueError("missing or duplicate task/mode")
    return stable([config, rows, json.loads((path / "metrics.json").read_text())])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("native", type=Path)
    parser.add_argument("container", type=Path)
    args = parser.parse_args()
    if read(args.native) != read(args.container):
        raise SystemExit("pilot parity mismatch")
    print("Matched 30 task traces and metrics excluding timings and host metadata")
