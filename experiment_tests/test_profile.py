import csv
import json
from pathlib import Path

import pytest

from experiment.profile import adapters
from experiment.profile.__main__ import DEMO, main
from experiment.profile.analysis import analyze


def dump(path, data):
    path.write_text(json.dumps(data))
    return path


def test_demo_and_reproducible_reports(tmp_path, capsys):
    path = tmp_path / "one"
    main(["demo", "--output", str(path)])
    profile = json.loads((path / "profile.json").read_text())
    assert profile["overall"]["rows"] == 9
    assert profile["overall"]["coverage"]["cost_usd"] == 8
    assert profile["review_evidence"]["costs"]["synthetic"] == {"rows": 4, "usd": 0.012}
    assert profile["workflows"][0]["clusters"]["sizes"] == [2, 2]
    with (path / "workflows.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [r["stage"] for r in rows] == ["review", "exclude", "collect"]
    assert "No savings" in capsys.readouterr().out
    main(["demo", "--output", str(tmp_path / "two")])
    for doc in path.iterdir():
        assert doc.read_bytes() == (tmp_path / "two" / doc.name).read_bytes()
    with pytest.raises(SystemExit):
        main(["demo", "--output", str(path)])


def test_opus_hashes_do_not_count_as_evidence(tmp_path):
    source = Path("learning/data/traces.jsonl")
    records, manifest = adapters.ingest(source)
    summary = analyze(records, manifest)["overall"]
    assert manifest["formats"] == {"canary": 2}
    assert summary["sessions"] == 1
    assert summary["totals"] == {"model_calls": 2, "input_tokens": 522, "output_tokens": 46}
    assert summary["coverage"]["arguments"] == summary["coverage"]["request"] == 0
    assert summary["coverage"]["observation"] == 1
    assert summary["costs"]["estimated"]["usd"] == pytest.approx(0.003008)
    assert records[0].sequence is None
    assert records[1].sequence == ("get_order_details",)


def test_generic_mapping_and_privacy(tmp_path, capsys):
    source = dump(
        tmp_path / "vendor.json",
        {
            "session": {"id": "PRIVATE-SESSION"},
            "prompt": "PRIVATE-REQUEST",
            "operations": [
                {"op": "stock_check", "in": {"sku": "PRIVATE-SKU"}, "out": "PRIVATE-RESULT"}
            ],
            "result": "PRIVATE-ANSWER",
            "billing": {"usd": 0.01},
            "token": "PRIVATE-SECRET",
        },
    )
    config = tmp_path / "mapping.yaml"
    config.write_text("""mapping:
  session_id: session.id
  request: prompt
  tools: operations
  tool_name: op
  tool_arguments: in
  tool_result: out
  answer: result
  cost_usd: billing.usd
""")
    out = tmp_path / "result"
    main(["analyze", str(source), "--mapping", str(config), "--output", str(out)])
    assert "PRIVATE" not in capsys.readouterr().out
    assert all("PRIVATE" not in file.read_text() for file in out.iterdir())
    item = json.loads((out / "profile.json").read_text())["workflows"][0]
    assert item["tools"] == ["stock_check"]
    assert item["costs"]["reported"]["usd"] == 0.01
    assert item["coverage"]["observation"] == 1
    assert item["coverage"]["arguments"] == 1


def test_metadata_only_does_not_embed_or_retain_content(monkeypatch):
    def forbidden():
        raise AssertionError("unexpected embedding initialization")

    monkeypatch.setattr("experiment.profile.analysis.Lexical", forbidden)
    records, manifest = adapters.ingest(DEMO, metadata_only=True)
    assert all(r.text is None for r in records)
    result = analyze(records, manifest)
    assert result["settings"]["encoder"] is None
    assert result["review_evidence"]["rows"] == 0
    assert result["workflows"][0]["stage"] == "collect"
    assert result["overall"]["coverage"]["observation"] == 0


def span(sid, start, operation, **attrs):
    attributes = {"gen_ai.operation.name": operation, **attrs}
    return {
        "traceId": "a" * 32,
        "spanId": sid * 16,
        "startTimeUnixNano": str(start),
        "endTimeUnixNano": "6000000",
        "status": {"code": 1},
        **({"parentSpanId": "1" * 16} if sid != "1" else {}),
        "attributes": [
            {"key": k, "value": {"intValue": str(v)} if type(v) is int else {"stringValue": v}}
            for k, v in attributes.items()
        ],
    }


def export(*spans):
    return {"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}


def test_otlp_reassembles_split_trace_deduplicates_and_orders_tools(tmp_path):
    tool = span("2", 30, "execute_tool", **{"gen_ai.tool.name": "read"})
    root = span("1", 1000000, "invoke_agent", **{"gen_ai.conversation.id": "private"})
    chat = span(
        "3",
        10,
        "chat",
        **{
            "gen_ai.usage.input_tokens": 45,
            "gen_ai.input.messages": '[{"role":"user","parts":[{"type":"text","content":"Check"}]}]',
        },
    )
    check = span("4", 20, "execute_tool", **{"gen_ai.tool.name": "check"})
    dump(tmp_path / "a.json", export(tool, root))
    dump(tmp_path / "b.jsonl", export(check, tool, chat))
    records, manifest = adapters.ingest(tmp_path)
    assert len(records) == 1
    r = records[0]
    assert manifest["skipped"] == {"duplicate_span": 1}
    assert r.sequence == ("check", "read")
    assert r.model_calls == 1 and r.input_tokens == 45 and r.output_tokens is None
    assert r.latency_ms == 5 and r.text == "Check"
    assert r.cost_usd is None and "observation" not in r.present
    check["startTimeUnixNano"] = tool["startTimeUnixNano"]
    dump(tmp_path / "b.jsonl", export(check, tool, chat))
    assert adapters.ingest(tmp_path)[0][0].sequence is None


def test_partial_and_unknown_costs(tmp_path):
    rows = [
        {"tools": ["lookup"], "cost_usd": v, "status": "failed"}
        for v in [0, None, -2, "unknown", True, 0.001]
    ]
    rows.append(
        {"request": "other", "tools": ["lookup", {}], "cost_usd": 0.01, "cost_kind": "estimated"}
    )
    report = analyze(*adapters.ingest(dump(tmp_path / "a.json", rows)))
    assert report["overall"]["coverage"]["cost_usd"] == 3
    assert report["overall"]["costs"]["reported"] == {"usd": 0.001, "rows": 2}
    assert report["overall"]["costs"]["estimated"]["usd"] == 0.01
    assert report["workflows"][0]["stage"] == "exclude"
    assert report["workflows"][0]["totals"]["model_calls"] is None
    assert report["workflows"][0]["rows"] == 6


@pytest.mark.parametrize(
    "change,stage",
    [
        ({"authorization": False}, "exclude"),
        ({"read_only": False}, "exclude"),
        ({"status": "denied"}, "exclude"),
        ({"read_only": None}, "check_contract"),
        ({"session_id": "same"}, "one_session"),
        ({"request": "[REDACTED]"}, "collect"),
        ({"model_calls": 0}, "exclude"),
        ({"model_calls": None}, "collect"),
    ],
)
def test_incomplete_or_unsafe_evidence_is_not_recommended(tmp_path, change, stage):
    rows = [dict(json.loads(line), **change) for line in DEMO.read_text().splitlines()[:2]]
    report = analyze(*adapters.ingest(dump(tmp_path / "rows.json", rows)))
    assert report["workflows"][0]["stage"] == stage
    assert report["review_evidence"]["rows"] == 0


def test_deduplication_and_collision(tmp_path):
    record = {"request_id": "test", "tools": ["lookup"], "cost_usd": 0.04}
    path = dump(tmp_path / "a.json", [record, record])
    rows, manifest = adapters.ingest(path)
    assert len(rows) == 1 and manifest["skipped"]["duplicate_request"] == 1
    with pytest.raises(ValueError):
        adapters.ingest(dump(path, [record, {**record, "cost_usd": 0}]))


def test_inspect_and_safe_failures(tmp_path, capsys):
    source = tmp_path / "in.jsonl"
    out = tmp_path / "profile"
    source.write_text('{"request":"SECRET"\n')
    with pytest.raises(SystemExit):
        main(["inspect", str(source), "--output", str(out)])
    assert "SECRET" not in capsys.readouterr().err and not out.exists()
    source.write_text('{"request":"SECRET","tools":["=SECRET()"]}\n')
    main(["inspect", str(source), "--output", str(out)])
    assert "SECRET" not in capsys.readouterr().out
    assert not (out / "workflows.csv").exists()
    assert json.loads((out / "profile.json").read_text())["overall"]["coverage"]["sequence"] == 0


def test_otlp_structured_messages_and_metadata_mode(tmp_path):
    call = span("1", 1, "chat", **{"gen_ai.usage.output_tokens": 0})
    call["attributes"].append(
        {
            "key": "gen_ai.input.messages",
            "value": {
                "arrayValue": {
                    "values": [
                        {
                            "kvlistValue": {
                                "values": [
                                    {"key": "role", "value": {"stringValue": "user"}},
                                    {"key": "content", "value": {"stringValue": "Where?"}},
                                ]
                            }
                        }
                    ]
                }
            },
        }
    )
    source = dump(tmp_path / "span.json", export(call))
    record = adapters.ingest(source)[0][0]
    assert record.text == "Where?" and record.output_tokens == 0
    assert record.input_tokens is None and record.sequence is None
    assert adapters.ingest(source, metadata_only=True)[0][0].text is None


def test_thresholds_and_stable_cluster_order(tmp_path):
    rows = [
        {"request": text, "tools": ["read"]}
        for text in ["what is my status", "show my status", "get package reference"]
    ]
    source = tmp_path / "input.json"
    original = analyze(*adapters.ingest(dump(source, rows)), threshold=0.5)
    shuffled = analyze(*adapters.ingest(dump(source, rows[::-1])), threshold=0.5)
    assert original["workflows"] == shuffled["workflows"]
    assert original["workflows"][0]["clusters"]["sizes"] == [2, 1]
    strict = analyze(*adapters.ingest(source), threshold=0.99, minimum=4)
    assert strict["workflows"][0]["clusters"]["sizes"] == [1, 1, 1]
    assert strict["workflows"][0]["stage"] == "rare"


def test_malformed_mapping_and_unsupported_input_fail_safely(tmp_path, capsys):
    mapping = tmp_path / "private.yaml"
    mapping.write_text("request: [SECRET")
    with pytest.raises(SystemExit):
        main(["inspect", str(DEMO), "--mapping", str(mapping)])
    assert "SECRET" not in capsys.readouterr().err
    with pytest.raises(ValueError):
        adapters.ingest(dump(tmp_path / "unknown.json", {"strategy": "rules", "turn": {}}))


def test_empty_tools_differ_from_missing_tools(tmp_path):
    source = dump(tmp_path / "rows.json", [{"tools": []}, {"request": "hello"}])
    rows, _ = adapters.ingest(source)
    assert rows[0].sequence == ()
    assert rows[1].sequence is None


def test_review_shares_group_economics_and_masked_examples(tmp_path):
    main(["demo", "--examples", "--output", str(tmp_path / "report")])
    out = tmp_path / "report"
    profile = json.loads((out / "profile.json").read_text())
    assert profile["recurring_sequences"] == 3 and profile["review_sequences"] == 1
    review = profile["review_evidence"]
    assert review["cost_shares"]["synthetic"] == {"total_usd": 0.026, "percent": 46.15}
    groups = profile["workflows"][0]["clusters"]["details"]
    assert [g["example"] for g in groups] == [
        "what is the order status for [id]",
        "what is the tracking number for [id]",
    ]
    assert all(g["totals"]["model_calls"] == 4 for g in groups)
    assert all(g["costs"]["synthetic"]["usd"] == 0.006 for g in groups)
    assert "observation" in profile["workflows"][2]["action"]
    for name in ("report.html", "report.md"):
        text = (out / name).read_text()
        assert "8 model calls" in text
        assert "$0.012 of $0.026 synthetic (46.15%)" in text
        assert "Prices for 8 of 9 requests" in text and "tracking number for [id]" in text
        assert "W510" not in text
    with (out / "clusters.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    assert rows[0]["synthetic_percent"] == "23.08"
    assert rows[0]["synthetic_export_usd"] == "0.026"
    assert rows[0]["reported_usd"] == ""


def test_shares_never_pool_price_kinds_or_infer_missing_values(tmp_path):
    source = dump(
        tmp_path / "costs.json",
        [
            {"tools": ["check"], "request": "check status", "cost_usd": 1, "model_calls": 1},
            {
                "tools": ["check"],
                "request": "check status",
                "cost_usd": 2,
                "cost_kind": "estimated",
            },
            {"tools": ["check"], "cost_usd": 0, "cost_kind": "synthetic", "model_calls": 0},
            {"tools": ["unknown"]},
            {"cost_usd": 3},
        ],
    )
    result = analyze(*adapters.ingest(source))
    item = result["workflows"][0]
    assert item["cost_shares"] == {
        "reported": {"total_usd": 4, "percent": 25},
        "estimated": {"total_usd": 2, "percent": 100},
        "synthetic": {"total_usd": 0, "percent": None},
    }
    assert result["workflows"][1]["cost_shares"] == {}
    groups = item["clusters"]["details"]
    assert groups[0]["coverage"]["model_calls"] == 1 and groups[0]["rows"] == 2
    assert groups[1]["label"] == "No usable text"
    assert groups[1]["costs"]["synthetic"]["usd"] == 0
    assert sum(g["rows"] for g in groups) == item["rows"]


def test_group_overflow_retains_costs(tmp_path, monkeypatch):
    monkeypatch.setattr("experiment.profile.analysis.MAX_CENTERS", 1)
    rows = [
        {"request": s, "tools": ["lookup"], "model_calls": 2, "cost_usd": 1}
        for s in ("cancel", "price", "status")
    ]
    result = analyze(*adapters.ingest(dump(tmp_path / "input.json", rows)), threshold=1)
    groups = result["workflows"][0]["clusters"]
    assert groups["unassigned"] == 2
    assert groups["details"][-1]["label"] == "Group limit"
    assert groups["details"][-1]["costs"]["reported"]["usd"] == 2
    assert groups["details"][-1]["totals"]["model_calls"] == 4


def test_examples_are_opt_in_and_suppress_private_tokens(tmp_path, capsys):
    source = dump(
        tmp_path / "in.json",
        {
            "tools": ["get_order"],
            "request": "Please check order status #W112233 Jane person@example.com https://private.test/ abcdef sk-test-778 <script> ",
            "answer": "privateanswer",
            "authorization": {"allowed": True, "secret": "topsecret"},
        },
    )
    for flags, name in [
        ([], "default"),
        (["--examples"], "example"),
        (["--metadata-only"], "meta"),
    ]:
        folder = tmp_path / name
        main(["analyze", str(source), *flags, "--output", str(folder)])
        rendered = capsys.readouterr().out + "".join(p.read_text() for p in folder.iterdir())
        assert ("please check order status" in rendered) == (name == "example")
        for token in (
            "w112233",
            "jane",
            "example.com",
            "private.test",
            "abcdef",
            "sk-test",
            "<script>",
            "privateanswer",
            "topsecret",
        ):
            assert token not in rendered.lower()
        assert (folder / "clusters.csv").exists() == (name != "meta")
    with pytest.raises(SystemExit):
        main(["demo", "--examples", "--metadata-only"])
    with pytest.raises(SystemExit):
        main(["inspect", str(source), "--examples"])


def test_html_is_self_contained_and_escaped(tmp_path):
    from html.parser import HTMLParser

    from experiment.profile.report import html

    class Check(HTMLParser):
        def __init__(self):
            super().__init__()
            self.stack = []
            self.seen = set()

        def handle_starttag(self, tag, attrs):
            assert tag not in {"script", "link", "iframe", "img", "object", "form"}
            assert not any(k in ("src", "href") or k.startswith("on") for k, _ in attrs)
            self.seen.add(tag)
            if tag != "meta":
                self.stack.append(tag)

        def handle_endtag(self, tag):
            assert self.stack.pop() == tag

    profile = analyze(*adapters.ingest(DEMO), examples=True)
    profile["workflows"][0]["clusters"]["details"][0]["example"] = "<script>alert(1)</script>"
    rendered = html(profile)
    assert "&lt;script&gt;" in rendered and "default-src 'none'" in rendered
    assert "@import" not in rendered and "url(" not in rendered
    parser = Check()
    parser.feed(rendered)
    assert parser.stack == []
    assert {"table", "style", "details", "summary", "title"} <= parser.seen
    main(["inspect", str(DEMO), "--output", str(tmp_path / "inspect")])
    assert (tmp_path / "inspect" / "report.html").exists()
    assert not (tmp_path / "inspect" / "clusters.csv").exists()
