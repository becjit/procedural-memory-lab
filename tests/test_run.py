import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from cpu_arc import dataset, provider
from cpu_arc.__main__ import main
from cpu_arc.cache import FAMILY, Prediction
from cpu_arc.metrics import Record, percentiles, summary


def test_denominators_and_false_positive():
    positive, negative = dataset.development()[0], dataset.development()[-1]
    hit = Prediction("hit", 1, FAMILY)
    rows = [
        Record(positive, hit, []),
        Record(negative, hit, []),
        Record(positive, Prediction("no_match"), []),
    ]
    scores = summary(rows, cache=True)
    assert scores["exact_accuracy"] == scores["wrong_family_rate"] == 1 / 3
    assert scores["coverage"] == 2 / 3 and scores["hit_accuracy"] == 0.5
    assert scores["false_positive_hits"] == scores["false_positive_hit_rate"] == 1
    assert scores["fallback_required_rate"] == 1 / 3
    assert percentiles(range(1, 101)) == {"samples": 100, "p50": 50, "p95": 95}
    assert not Record(negative, Prediction("invalid_response"), []).correct


def test_manifest_tampering(tmp_path, monkeypatch):
    for file in dataset.DATA.iterdir():
        if file.is_file():
            (tmp_path / file.name).write_bytes(file.read_bytes())
    monkeypatch.setattr(dataset, "DATA", tmp_path)
    with (tmp_path / "test.jsonl").open("a") as out:
        out.write((tmp_path / "test.jsonl").read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="frozen manifest"):
        dataset.frozen()


def test_offline_cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret-canary")
    monkeypatch.setattr(provider, "HTTPSConnection", lambda *a, **kw: pytest.fail("network"))
    Path("experiment.toml").write_text('source_model = "claude-test"')
    monkeypatch.setattr(sys, "argv", ["cpu_arc", "--run-id", "demo", "--repeats", "2"])
    assert provider.source("claude-test")("query").status == "skipped_stub"
    main()
    directory = Path("artifacts/demo")
    files = {p.name: p.read_text() for p in directory.iterdir()}
    assert "secret-canary" not in str(files)
    assert {
        "environment.json",
        "dataset_manifest.json",
        "failure_analysis.md",
        "README.md",
    } <= files.keys()
    assert json.loads(files["config.json"])["source_model"] == "claude-test"
    scores = json.loads(files["metrics.json"])
    assert scores["A_source"]["status"] == "skipped_stub" and "overall" not in scores["A_source"]
    b, c = scores["B_exact"]["overall"], scores["C_procedure"]["overall"]
    assert b["hit_accuracy"] is None and b["hits"] == 0
    assert c["false_positive_hits"] == 0 and c["hits"] > 0
    assert c["tokens"] is None and c["cost_per_request_usd"] is None
    assert c["latency_ns"]["end_to_end"]["samples"] == 2 * c["cases"]
    assert c["latency_ns"]["execution"]["samples"] == 2 * c["hits"]
    records = [json.loads(line) for line in files["predictions.jsonl"].splitlines()]
    assert len(records) == 2 * c["cases"] and all(len(r["samples_ns"]) == 2 for r in records)
    with pytest.raises(SystemExit):
        main()
    monkeypatch.setattr(sys, "argv", ["cpu_arc", "--allow-paid"])
    with pytest.raises(SystemExit):
        main()


def test_provider_opt_in(monkeypatch):
    connection = MagicMock()
    monkeypatch.setattr(provider, "HTTPSConnection", connection)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ValueError):
        provider.source("claude-test", allow_paid_api=True)
    connection.assert_not_called()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret-canary")
    solve = provider.source("claude-test", allow_paid_api=True)
    response = connection.return_value.getresponse.return_value
    response.status = 200
    for text, expected in [
        ("6", "answered"),
        ("ABSTAIN", "abstain"),
        ("print(6)", "invalid_response"),
    ]:
        response.read.return_value = json.dumps(
            {
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": text}],
                "usage": {"input_tokens": 11, "output_tokens": 1},
            }
        )
        result = solve("Count the divisors of 12.")
        assert result.status == expected and result.tokens["input_tokens"] == 11
        assert "secret-canary" not in repr(result)
    assert json.loads(connection.return_value.request.call_args.args[2])["model"] == "claude-test"
    response.status = 401
    with pytest.raises(RuntimeError, match="HTTP 401"):
        solve("test")
