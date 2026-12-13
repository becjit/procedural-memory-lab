"""Recover omitted fields only when the frozen input and both prompt receipts agree."""

import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from m2.retail import POLICY, TOOL, extract
from pilot.contracts import Prompt, digest
from pilot.retail import Retail, intent

SAVED = Path(__file__).parent / "data/traces.jsonl"
ROW = "acb9f32090a7961974538f410f37fa4b342ca8341394d41662afe329670af723"
CONFIG = "02aa21c65828d48f944d936390eeeff05cb4103c77dfef006b7e2a4acbaca78b"


def require(ok, code):
    if not ok:
        raise ValueError(code)


def capture(trace=SAVED, task_id="25", number=2):
    raw = trace.with_name("config.json").read_bytes()
    cfg = json.loads(raw)
    selected = [
        line
        for line in trace.read_bytes().splitlines(keepends=True)
        if (r := json.loads(line))["task_id"] == task_id and r["mode"] == "v3_fallback"
    ]
    require(len(selected) == 1 and number > 0, "ambiguous source")
    row = json.loads(selected[0])
    hashes = [sha256(data).hexdigest() for data in (selected[0], raw)]
    if trace.resolve() == SAVED.resolve() or cfg["run_id"] == "opus-55-canary-v1-live":
        require(hashes == [ROW, CONFIG], "source pin mismatch")
    bench = Retail(None)
    task = next(t for t in bench.load() if t.id == task_id)
    env = bench.reset(task, row["mode"])
    text = task.turns[number - 1]
    turn = row["turns"][number - 1]
    route = turn["route"]
    req = extract(text)
    grade = bench.evaluate(task, env, row["turns"])
    require(
        row["initial_state"] == row["final_state"] == env.fingerprint()
        and route["policy_version"] == POLICY
        and row["settings_hash"] == digest(cfg["settings"])
        and row["benchmark"] == bench.name
        and cfg["llm"] == row["provider"] == "anthropic"
        and grade == row["grade"]
        and grade["task_success"]
        and turn["failure"] is None
        and turn["turn"] == number
        and turn["fallback"] is True
        and not route["execution_attempted"]
        and route["variant"] == "v3"
        and turn["request_hash"] == digest(text)
        and intent(req.text) == "tracking",
        "ineligible source",
    )
    (tool,) = turn["tools"]
    action = {"tool": TOOL, "arguments": asdict(req.args)}
    require(
        tool["tool"] == TOOL
        and tool["action_hash"] == digest(action)
        and tool["allowed"]
        and not tool["denied"],
        "action mismatch",
    )
    observation = env.execute(TOOL, action["arguments"], text)
    require(
        tool["observation"] == observation
        and turn["answer"]
        and turn["answer"] == observation.get("tracking"),
        "observation mismatch",
    )
    history = ({"action": action, "observation": observation},)
    for call, past in zip(turn["calls"], [(), history], strict=True):
        require(
            call["remote"]
            and call["provider"] == row["provider"]
            and not call["error"]
            and call["prompt_hash"] == digest(asdict(Prompt(env.instructions, text, past))),
            "prompt mismatch",
        )
    summaries = [
        summary
        for call in turn["calls"]
        for summary in call.get("provider_summary", {}).get("summaries", [])
        if isinstance(summary, str) and summary.strip()
    ]
    return {
        "trace_id": f"{cfg['run_id']}/{task_id}/{row['mode']}/{number}",
        "row_sha256": hashes[0],
        "config_sha256": hashes[1],
        "model": cfg["settings"]["model"],
        "policy": POLICY,
        "environment": bench.manifest["version"],
        "state": env.fingerprint(),
        "tool_revision": bench.manifest["reference"]["commit"],
        "session": asdict(env.context),
        "request": text,
        "action": action,
        "observation": observation,
        "answer": turn["answer"],
        "recovery": "Request and arguments recovered from frozen inputs. Request, action and both prompt hashes verified.",
        "provider_summary": {
            "status": "returned" if summaries else "unavailable_in_saved_trace",
            "summaries": summaries,
        },
        "evaluator": grade,
        "recorded_turn": turn,
    }
