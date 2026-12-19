"""Exercise genuine Gemini CLI stdout with scripted, offline model responses."""

import json
from pathlib import Path

import pytest

from experiment.profile.__main__ import main
from experiment.profile.adapters import ingest

STREAMS = Path(__file__).parents[1] / "examples/gemini-cli/streams"


def events(name="01"):
    return [json.loads(line) for line in (STREAMS / f"{name}.jsonl").read_text().splitlines()]


def write_stream(path, items):
    path.write_text("".join(json.dumps(item) + "\n" for item in items))
    return path


def test_gemini_captures_count_invocations_not_events(tmp_path, capsys):
    run = tmp_path / "report"
    main(["analyze", str(STREAMS), "--output", str(run)])
    profile = json.loads((run / "profile.json").read_text())
    info = profile["overall"]
    assert profile["manifest"]["formats"] == {"gemini_cli": 7}
    assert profile["manifest"]["skipped"] == {"gemini_tool_error": 1}
    assert info["rows"] == info["sessions"] == 7
    assert info["totals"] == {"input_tokens": 3600, "output_tokens": 141, "model_calls": None}
    assert info["coverage"]["explicit_no_tools"] == 1
    assert info["coverage"]["observation"] == 0 and info["costs"] == {}
    assert info["coverage"]["request_id"] == 0
    assert info["statuses"] == {"success": 6, "unknown": 1}
    assert [(w["tools"], w["rows"]) for w in profile["workflows"]] == [
        (["read_file"], 4),
        (["list_directory", "read_file"], 2),
    ]
    assert profile["review_evidence"]["rows"] == 0
    assert info["p50_ms"] == 36 and info["p95_ms"] == 45
    output = capsys.readouterr().out
    assert "3,600" in output and "No savings estimate" in output
    for text in [output, *(p.read_text() for p in run.iterdir())]:
        assert not any(
            secret in text for secret in ("blue.txt", "Monday.", events()[0]["session_id"])
        )


def test_tool_error_followed_by_cli_success_is_inconclusive(tmp_path):
    stream = events("06")
    assert stream[-1]["status"] == "success"
    path = write_stream(tmp_path / "input.jsonl", stream)
    records, _ = ingest(path)
    record = records[0]
    assert record.status == "unknown" and record.sequence == ("read_file",)
    assert "observation" not in record.present and "answer" in record.present
    assert record.read_only is None and record.authorized is None


def test_tools_match_by_id_and_metadata_mode_discards_text(tmp_path):
    stream = events("04")
    stream[3]["output"] = "first result"
    stream[5]["output"] = "second result"
    stream[3:6] = [stream[4], stream[5], stream[3]]
    path = write_stream(tmp_path / "input.jsonl", stream)
    normal = ingest(path)[0][0]
    private = ingest(path, metadata_only=True)[0][0]
    assert normal.sequence == private.sequence == ("list_directory", "read_file")
    assert normal.text and private.text is None
    hidden = {"request", "answer", "arguments", "observation"}
    assert hidden <= normal.present and not hidden.intersection(private.present)
    assert normal.input_tokens == private.input_tokens == 780


def test_partial_stream_preserves_request_without_guessing_workflow(tmp_path):
    data = events()
    write_stream(tmp_path / "a.jsonl", data[:-1])
    data[0]["timestamp"] = "2026-12-20T01:00:00.000Z"
    data[-1]["stats"]["tool_calls"] = 2
    write_stream(tmp_path / "b.jsonl", data)
    write_stream(tmp_path / "fragment.jsonl", data[3:])
    records, manifest = ingest(tmp_path)
    assert len(records) == 2 and records[0].session == records[1].session
    assert all(r.status == "unknown" and r.sequence is None for r in records)
    assert records[0].input_tokens is None and records[1].input_tokens == 460
    assert manifest["skipped"] == {
        "gemini_missing_result": 1,
        "gemini_incomplete_tools": 1,
        "unattached_stream_event": 3,
    }


def test_gemini_duplicate_invocations_and_conflicts(tmp_path):
    data = events("06")
    write_stream(tmp_path / "a.jsonl", data)
    path = write_stream(tmp_path / "b.jsonl", data)
    records, manifest = ingest(tmp_path)
    assert len(records) == 1
    assert manifest["skipped"] == {"duplicate_request": 1, "gemini_tool_error": 1}
    data[-1]["stats"]["input_tokens"] += 1
    with pytest.raises(ValueError):
        ingest(write_stream(path, data).parent)


@pytest.mark.parametrize("problem", ["repeated", "unmatched", "concatenated"])
def test_ambiguous_stream_rejected(tmp_path, problem):
    data = events()
    if problem == "repeated":
        data.insert(3, data[2])
    elif problem == "unmatched":
        data[3]["tool_id"] = "other"
    else:
        data.extend(events("02"))
    with pytest.raises(ValueError):
        ingest(write_stream(tmp_path / "input.jsonl", data))
