import hashlib
import json
import sys
from pathlib import Path

import pytest

from m2 import evaluation
from m2.__main__ import main
from m2.embedding import DATA
from m2.evaluation import evaluate, fixtures, summarize
from m2.router import Router


def test_gold_join_is_offline():
    _, requests, gold = fixtures("dev")
    row = requests[0]
    first = evaluate(Router(), [row], gold)[0]
    gold[row["case_id"]]["arguments"]["order_id"] = "#W1000002"
    altered = evaluate(Router(), [row], gold)[0]
    assert (
        first["execution_success"]
        and altered["worker_completed"]
        and not altered["execution_success"]
    )
    assert first["result"] == altered["result"]
    assert summarize([altered])["variants"]["retail_rules"]["safe_reused_n"] == 0


def test_split_groups_and_file_integrity(tmp_path, monkeypatch):
    _, dev, labels = fixtures("dev")
    _, audit, other = fixtures("audit")
    assert {r["group"] for r in labels.values()}.isdisjoint(r["group"] for r in other.values())
    assert {r["text"] for r in dev}.isdisjoint(r["text"] for r in audit)
    for path in DATA.glob("*.*"):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    monkeypatch.setattr(evaluation, "DATA", tmp_path)
    (tmp_path / "dev.labels.jsonl").write_text("{}")
    with pytest.raises(ValueError, match="hash mismatch"):
        fixtures("dev")


def test_offline_reports(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TYPESAFE_API_KEY", "never-log")
    monkeypatch.setitem(sys.modules, "typesafe_sdk", None)
    monkeypatch.setattr(sys, "argv", ["m2", "--run-id", "report"])
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in DATA.glob("*.*")}
    main()
    directory = Path("artifacts/report")
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == h for p, h in before.items())
    assert all("never-log" not in p.read_text() for p in directory.iterdir())
    traces = [json.loads(line) for line in (directory / "traces.jsonl").read_text().splitlines()]
    assert len(traces) == 96
    assert all(t["task_success"] is None and t["cost_usd"] is None for t in traces)
    assert all(t["remote_calls"] == 0 for t in traces)
    metrics = json.loads((directory / "metrics.json").read_text())
    variants = metrics["variants"]
    assert all(v["unsafe_execution_attempts_n"] == 0 for v in variants.values())
    assert "MOCKED" in variants["v4_mock"]["warning"]
    assert variants["v3"]["eligible_n"] == 12
    assert variants["v3"]["safe_reused_n"] > 0
    assert variants["v3"]["unsafe_95pct_ci"][1] > 0
    assert all(
        a["candidates"] == b["candidates"]
        for a, b in zip(
            [r for r in traces if r["variant"] == "v3"],
            [r for r in traces if r["variant"] == "v4_mock"],
            strict=True,
        )
    )
    with pytest.raises(SystemExit):
        main()


@pytest.mark.parametrize(
    "flags",
    [
        ["--allow-paid-api"],
        ["--live-jev-smoke"],
        ["--allow-p"],
        ["--allow-paid-api", "--live-jev-smoke", "--split", "audit"],
    ],
)
def test_no_partial_opt_in(monkeypatch, flags):
    monkeypatch.setattr(sys, "argv", ["m2", *flags])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
