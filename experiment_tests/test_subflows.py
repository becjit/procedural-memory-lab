import json

import pytest

from experiment.profile.__main__ import main
from experiment.profile.operations import READ, WRITE
from experiment.profile.subflows import Call, Step, analyze, text_size, timelines
from semantic.encoders import Lexical


def step(session, family="Read", outcome="OK", risk=READ, usd=1):
    s = Step(session, 1, usd)
    s.calls["id"] = Call(family, risk, "read the current files", outcome, 4)
    return s


def test_overlapping_pairs_and_triples_do_not_double_count():
    streams = [[step(s), step(s), step(s)] for s in ("a", "b")]
    data = analyze(streams, Lexical(), 0.75)
    assert [r["recurring"] for r in data["diagnostics"]] == [6, 4, 2]
    assert data["scope"]["All responses"]["usd"] == 6
    for row in list(data["scope"].values())[1:]:
        assert row == {"responses": 4, "priced": 4, "usd": 4}
    assert data["prediction"] == {"scored": 4, "correct": 4, "baseline": 4}
    assert data["retrieval"] == data["prediction"]


@pytest.mark.parametrize(
    "reason", ["break", "batch", "missing", "error", "same_session", "no_tool"]
)
def test_no_invented_links(reason):
    streams = []
    for s in ("a", "b"):
        if reason == "same_session":
            s = "a"
        x, y = step(s), step(s)
        if reason == "break":
            x.boundary = True
        elif reason == "batch":
            x.calls["second"] = step(s).single
        elif reason == "missing":
            x.single.outcome = "Missing"
        elif reason == "error":
            y.single.outcome = "Error"
        elif reason == "no_tool":
            y.calls.clear()
        streams.append([x, y])
    data = analyze(streams, Lexical(), 0.75)
    assert data["patterns"] == []
    assert data["scope"]["Recurring internal steps"]["responses"] == 0


def test_missing_description_is_unknown_and_writes_stay_excluded():
    streams = [[step(s), step(s, "Tests", risk=WRITE, usd=None)] for s in ("a", "b")]
    data = analyze(streams, Lexical(), 0.75)
    assert data["patterns"][0]["similar"] == 2
    assert data["patterns"][0]["similar_usd"] is None
    assert data["scope"]["Inspection with matching descriptions"]["responses"] == 0
    streams[0][0].single.description = ""
    data = analyze(streams, Lexical(), 0.75)
    assert data["diagnostics"][1]["described"] == 1
    assert data["diagnostics"][1]["comparable"] == 0
    assert not data["patterns"][0]["similar"]


def test_prediction_never_uses_own_session():
    streams = [[step("a"), step("a", "cat")] for _ in range(3)]
    streams.append([step("b"), step("b", "grep")])
    data = analyze(streams, Lexical(), 0.75)
    assert data["retrieval"] == data["prediction"] == {"scored": 4, "correct": 0, "baseline": 0}


def test_recorded_bytes_do_not_guess_token_counts():
    assert text_size("☀") == 3
    assert text_size([{"type": "text", "text": "hello"}]) == 5
    assert text_size([{"type": "image", "source": "private"}]) is None
    assert text_size(None) is None


def write_session(path, i, command):
    def assistant(mid, blocks):
        return {
            "type": "assistant",
            "message": {
                "id": str(i) + mid,
                "content": blocks,
                "model": "claude-opus-5-5",
                "usage": {
                    "input_tokens": 50,
                    "output_tokens": 10,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                },
            },
        }

    def tool(key):
        return {
            "type": "tool_use",
            "id": key,
            "name": "Bash",
            "input": {"description": "inspect private file content", "command": command},
        }

    def result(key):
        return {
            "type": "user",
            "message": {
                "content": [{"type": "tool_result", "tool_use_id": key, "content": "private-text"}]
            },
        }

    rows = [
        {
            "type": "user",
            "origin": {"kind": "human"},
            "promptId": str(i),
            "message": {"content": "private-prompt"},
        },
        assistant("a", [{"type": "text", "text": "private answer"}]),
        assistant("a", [tool("1")]),
        result("1"),
        assistant("b", [tool("2")]),
        result("2"),
        assistant("c", [tool("3"), tool("4")]),
        result("4"),
        result("3"),
    ]
    path.write_text(
        "".join(
            json.dumps({**r, "timestamp": f"2026-03-0{i}T00:00:00Z", "sessionId": "s" + str(i)})
            + "\n"
            for r in rows
        )
    )


def test_end_to_end_frozen_inputs_no_content_no_execution(tmp_path, capsys):
    for i in range(1, 6):
        cmd = "git status" if i != 3 else f"cat $(touch {tmp_path / 'forbidden'})"
        write_session(tmp_path / f"{i}.jsonl", i, cmd)
    streams, n = timelines([(tmp_path / "1.jsonl", False)])
    assert n == 1 and len(streams[0]) == 3
    assert [len(s.calls) for s in streams[0]] == [1, 1, 2]
    assert all(c.size == 12 for s in streams[0] for c in s.calls.values())
    split = tmp_path / "split"
    main(["freeze-claude", str(tmp_path), "--output", str(split)])
    out = tmp_path / "run"
    args = [
        "subflows-claude",
        str(tmp_path),
        "--split",
        str(split / "split.json"),
        "--output",
        str(out),
    ]
    main(args)
    data = json.loads((out / "subflows.json").read_text())
    assert data["prompts"] == 3 and data["multi_tool_responses"] == 3
    assert data["scope"]["All responses"]["responses"] == 9
    assert data["scope"]["Recurring internal steps"]["responses"] == 2
    assert not (tmp_path / "forbidden").exists()
    text = "".join(file.read_text() for file in out.iterdir())
    assert "private-prompt" not in capsys.readouterr().out
    for secret in ("private", "forbidden", str(tmp_path), "touch "):
        assert secret not in text
    with pytest.raises(SystemExit):
        main(args)
    with pytest.raises(SystemExit):
        main(["subflows-claude", str(tmp_path)])
