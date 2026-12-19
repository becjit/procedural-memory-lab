import json

import pytest

from experiment.profile import discovery
from experiment.profile.__main__ import main
from experiment.profile.operations import READ, UNKNOWN, WRITE, shell
from experiment.profile.split import discovery_files, freeze
from semantic.encoders import Lexical


def session(source, i, prompt_id=None, text="please check repository status", cmd="git status"):
    rows = [
        {
            "type": "user",
            "origin": {"kind": "human"},
            "promptId": prompt_id or f"hidden-{i}",
            "message": {"content": text},
        },
        {
            "type": "assistant",
            "message": {
                "id": f"secret-{i}",
                "model": discovery.OPUS,
                "content": [
                    {"type": "tool_use", "name": "Bash", "input": {"command": cmd}, "id": "t"}
                ],
                "usage": {
                    "input_tokens": 100,
                    "output_tokens": 50,
                    "cache_read_input_tokens": 200,
                    "cache_creation_input_tokens": 100,
                    "cache_creation": {
                        "ephemeral_5m_input_tokens": 20,
                        "ephemeral_1h_input_tokens": 80,
                    },
                },
            },
        },
        {
            "type": "user",
            "message": {
                "content": [
                    {"type": "tool_result", "tool_use_id": "t", "content": "private result"}
                ]
            },
        },
    ]
    path = source / f"private-{i}.jsonl"
    path.write_text(
        "".join(
            json.dumps({**r, "sessionId": f"session-{i}", "timestamp": f"2026-01-{i:02}T12:00:00Z"})
            + "\n"
            for r in rows
        )
    )
    return path


@pytest.mark.parametrize(
    "cmd,family,risk",
    [
        ("git status", "Git status", READ),
        ("git diff --output=x", "Git diff", UNKNOWN),
        ("cd src && git status", "Git status", UNKNOWN),
        ("git status && git push", "Git status", UNKNOWN),
        ("tail log", "tail", READ),
        ("cat a > file", "cat", WRITE),
        ("git reset --hard", "Git other", WRITE),
        ("npm install react", "Dependencies", WRITE),
        ("python -m pytest", "Tests", WRITE),
        ("cat $(touch test)", "cat", UNKNOWN),
        ("curl https://example.com", "Network or API", WRITE),
        ("rg --pre=cmd pattern", "rg", UNKNOWN),
        ("'bad", "Unknown", UNKNOWN),
        ("docker build .", "Build or deployment", WRITE),
    ],
)
def test_shell_is_labelled_conservatively(cmd, family, risk):
    assert shell(cmd) == (family, risk)


def test_freeze_preserves_groups_and_detects_changes(tmp_path):
    for i in range(1, 7):
        session(tmp_path, i, prompt_id="shared" if i in {1, 6} else None)
    out = tmp_path / "split"
    assert freeze(tmp_path, out) == {"discovery": 3, "development": 1, "held_out": 1}
    assert "private" not in (out / "split.json").read_text()
    paths = discovery_files(tmp_path, out / "split.json")
    assert {p.name for p, _ in paths} == {f"private-{i}.jsonl" for i in (1, 2, 3, 6)}
    session(tmp_path, 5, text="changed")
    with pytest.raises(ValueError, match="snapshot"):
        discovery_files(tmp_path, out / "split.json")


def test_discovery_has_no_execution_or_heldout_leakage(tmp_path, capsys):
    for i in range(1, 6):
        session(
            tmp_path,
            i,
            text="please check repository status" if i <= 3 else "heldout text example",
            cmd="git status" if i <= 2 else f"cat $(touch {tmp_path / 'forbidden'})",
        )
    split = tmp_path / "frozen"
    main(["freeze-claude", str(tmp_path), "--output", str(split)])
    out = tmp_path / "report"
    main(
        [
            "discover-claude",
            str(tmp_path),
            "--split",
            str(split / "split.json"),
            "--output",
            str(out),
        ]
    )
    report = json.loads((out / "discovery.json").read_text())
    assert report["stages"]["All requests"]["requests"] == 3
    assert report["stages"]["Inspection groups for review"]["requests"] == 2
    assert report["stages"]["All requests"]["associated_usd"] == pytest.approx(3 * 0.00218)
    assert report["cross_check"]["aligned_matches"] == 2
    assert not (tmp_path / "forbidden").exists()
    rendered = capsys.readouterr().out + "".join(p.read_text() for p in out.iterdir())
    for secret in (
        "secret-",
        "session-",
        "please check",
        "private result",
        "touch ",
        "heldout text",
    ):
        assert secret not in rendered
    with pytest.raises(SystemExit):
        main(["discover-claude", str(tmp_path), "--examples"])


def test_missing_cache_duration_or_model_is_unpriced():
    assert discovery.price({"model": "unknown"}) is None
    assert (
        discovery.price(
            {
                "model": discovery.OPUS,
                "usage": {
                    "input_tokens": 5,
                    "output_tokens": 4,
                    "cache_read_input_tokens": 10,
                    "cache_creation_input_tokens": 100,
                },
            }
        )
        is None
    )


def test_retail_separates_two_intents_and_excludes_missing_evidence(tmp_path):
    result = discovery.run(None, None, "lexical", tmp_path / "report")
    assert result["price_kind"] == "Synthetic"
    assert result["stages"]["All requests"]["priced"] == 8
    assert result["stages"]["Inspection groups for review"]["associated_usd"] == 0.012
    assert [g["requests"] for g in result["ranked"] if g["action"] == "Review"] == [2, 2]
    assert result["ranked"][0]["action"] == "Incomplete evidence"


def test_repeated_writes_and_failed_reads_cannot_enter_review():
    cases = [
        discovery.Case(str(i), "please check the files", ("Bash",), [(label, risk)], 1, 1.0, ok)
        for label, risk, ok in [
            ("Tests", WRITE, True),
            ("cat", READ, False),
            ("Script", UNKNOWN, True),
        ]
        for i in range(2)
    ]
    data = discovery.screen(cases, Lexical(), 0.75)
    assert data["stages"]["Similar wording and operations"]["requests"] == 6
    assert data["stages"]["Inspection groups for review"]["requests"] == 0
