import json

import pytest

from experiment.profile.__main__ import main
from experiment.profile.claude import inventory


def write(path, items, session="private_session"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as out:
        for item in items:
            out.write(json.dumps({"sessionId": session, **item}) + "\n")
    return path


def prompt(key="private_prompt", kind="human"):
    return {
        "type": "user",
        "origin": {"kind": kind},
        "promptId": key,
        "message": {"content": "private_request"},
    }


def response(key="private_response", tool="Read", output=12):
    return {
        "type": "assistant",
        "message": {
            "id": key,
            "model": "private_model",
            "usage": {
                "input_tokens": 2,
                "cache_read_input_tokens": 15,
                "cache_creation_input_tokens": 8,
                "output_tokens": output,
            },
            "content": [
                {
                    "type": "tool_use",
                    "name": tool,
                    "id": key,
                    "input": {"command": "private_action"},
                }
            ],
        },
    }


def receipt(key="private_response", error=False):
    return {
        "type": "user",
        "message": {
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": key,
                    "is_error": error,
                    "content": "private_result",
                }
            ]
        },
    }


def test_claude_separates_responses_from_blocks_and_agents(tmp_path):
    events = [
        prompt(),
        response(),
        receipt(),
        prompt("notify", "task-notification"),
        response("notification"),
    ]
    extra = response()
    extra["message"]["content"] = [{"type": "text", "text": "private_text"}]
    events.insert(1, extra)
    write(tmp_path / "project/session.jsonl", events)
    write(tmp_path / "project/session/subagents/agent-a.jsonl", [prompt(), response("agent")])
    data = inventory(tmp_path)
    assert data["session_count"] == 1
    assert data["human"]["prompts"] == data["human"]["responses"] == 1
    assert data["human"]["tool_calls"] == 1
    assert data["usage"]["main"]["responses"] == 2
    assert data["usage"]["subagents"]["responses"] == 1
    assert data["human"]["cache_read_input_tokens"] == 15
    assert data["human"]["cache_creation_input_tokens"] == 8
    assert data["human"]["output_tokens"] == 12
    assert data["counts"]["repeated_response_blocks"] == 1
    assert not data["patterns"]


def test_inventory_output_is_aggregate_and_private(tmp_path, capsys):
    source = tmp_path / "private_folder"
    write(
        source / "a.jsonl",
        [prompt(), response(), receipt(), prompt("another"), response("unknown", "private_tool")],
    )
    write(source / "b.jsonl", [prompt(), response("b"), receipt("b", True)], "private_second")
    write(source / "c.jsonl", [prompt(), response("c")], "private_third")
    folder = tmp_path / "out"
    main(["claude-inventory", str(source), "--output", str(folder)])
    data = json.loads((folder / "inventory.json").read_text())
    assert data["recurring"]["prompts"] == 3
    assert data["recurring"]["tool_errors"] == data["recurring"]["missing_results"] == 1
    assert data["lookup_only"]["prompts"] == 1
    assert data["tool_counts"]["Other"] == 1
    assert data["patterns"][0]["sequence"] == "Read"
    assert "private_" not in "".join(p.read_text() for p in folder.iterdir())
    assert "private_" not in capsys.readouterr().out
    assert "75.00%" in (folder / "report.html").read_text()
    assert "Read" in (folder / "patterns.csv").read_text()
    for extra in ([], ["--examples"], ["--model", "bge"]):
        with pytest.raises(SystemExit):
            main(["claude-inventory", str(source), "--output", str(folder), *extra])


def test_inventory_requires_independent_sessions_and_human_origin(tmp_path):
    write(
        tmp_path / "a.jsonl",
        [
            prompt(),
            response("a", "Bash"),
            prompt("2"),
            response("b", "Bash"),
            prompt("3", None),
            response("c", "Bash"),
        ],
    )
    data = inventory(tmp_path)
    assert not data["patterns"]
    assert data["human"]["prompts"] == 2
    assert data["human"]["responses"] == 2
    assert data["usage"]["main"]["responses"] == 3
    write(tmp_path / "b.jsonl", [prompt(), response("d", "Bash")], "second")
    assert inventory(tmp_path)["includes_shell"]["prompts"] == 3
    assert inventory(tmp_path, 3)["recurring"]["prompts"] == 0


def test_inventory_conflicting_response_usage_fails_closed(tmp_path):
    write(tmp_path / "bad.jsonl", [prompt(), response(), response(output=40)])
    with pytest.raises(ValueError, match="conflicting"):
        inventory(tmp_path)
