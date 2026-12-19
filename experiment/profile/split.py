"""Local session partitions. The manifest contains only file digests and counts."""

import json
from datetime import UTC, datetime
from hashlib import sha256

from .claude import transcripts


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def freeze(source, output):
    """Group related files before partitioning by first recorded activity."""
    groups = []
    for path, side in transcripts(source):
        if side:
            continue
        keys, dates = set(), []
        before = digest(path)
        with path.open("rb") as stream:
            for line in stream:
                if not line.strip():
                    continue
                event = json.loads(line)
                if event.get("type") not in {"assistant", "user"} or event.get("isSidechain"):
                    continue
                for field in ("sessionId", "promptId", "uuid"):
                    if event.get(field):
                        keys.add((field, event[field]))
                if event.get("timestamp"):
                    dates.append(datetime.fromisoformat(event["timestamp"]).astimezone(UTC))
        if not keys or not dates:
            continue
        if digest(path) != before:
            raise ValueError("file changed during freeze")
        hashes = {before}
        for group in groups.copy():
            if keys.intersection(group[0]):
                keys.update(group[0])
                dates.append(group[1])
                hashes.update(group[2])
                groups.remove(group)
        groups.append((keys, min(dates), hashes))
    groups.sort(key=lambda g: (g[1], sorted(g[2])))
    n = len(groups)
    if n < 5:
        raise ValueError("at least five independent groups required")
    parts = {
        "discovery": groups[: 3 * n // 5],
        "development": groups[3 * n // 5 : 4 * n // 5],
        "held_out": groups[4 * n // 5 :],
    }
    manifest = {
        "version": 1,
        "order": "first_activity",
        "partitions": {name: [sorted(g[2]) for g in items] for name, items in parts.items()},
    }
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    (output / "split.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {name: len(items) for name, items in parts.items()}


def discovery_files(source, manifest):
    parts = json.loads(manifest.read_bytes())
    if parts.get("version") != 1:
        raise ValueError("unsupported split")
    split = parts["partitions"]
    all_files = [d for k in ("discovery", "development", "held_out") for g in split[k] for d in g]
    if len(all_files) != len(set(all_files)) or not all(
        split.get(k) for k in ("discovery", "development", "held_out")
    ):
        raise ValueError("overlapping or empty partitions")
    paths = {digest(p): p for p, side in transcripts(source) if not side}
    if not set(all_files) <= paths.keys():
        raise ValueError("snapshot changed")
    return [(paths[d], False) for g in split["discovery"] for d in g]
