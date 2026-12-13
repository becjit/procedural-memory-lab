import hashlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from pilot import tau
from pilot.retail import frozen


def test_verify_checkout(tmp_path, monkeypatch):
    source = frozen("retail.json")
    ids = [t["id"] for t in source["tasks"]]
    ref = source["reference"]
    data = tmp_path / "data/tau2"
    for folder in ["benchmarks", "task_subsets", "domains/retail"]:
        (data / folder).mkdir(parents=True)
    subset = data / "task_subsets/retail_50.json"
    subset.write_text(json.dumps({"task_ids": ids}))
    ref["subset_sha256"] = hashlib.sha256(subset.read_bytes()).hexdigest()
    monkeypatch.setattr(tau, "frozen", lambda _: source)
    monkeypatch.setattr(
        tau.subprocess,
        "check_output",
        lambda cmd, text: ref["commit"] if "rev-parse" in cmd else "",
    )
    frame = {
        "cells": [
            {"domain": "retail", "language": "en", "binding_revision": ref["binding_revision"]}
        ],
        "revision": ref["revision"],
        "benchmark_version": ref["frame"],
        "task_subsets": {"retail": {"name": "retail_50", "sha256": ref["subset_sha256"]}},
    }
    (data / "benchmarks/text.json").write_text(json.dumps(frame))
    (data / "domains/retail/tasks.json").write_text(json.dumps([{"id": i} for i in ids]))
    for f in ("db.json", "policy.md"):
        (data / "domains/retail" / f).write_text("fixture")
    assert tau.verify_checkout(tmp_path)["ids"] == ids
    subset.write_text("{}")
    with pytest.raises(ValueError):
        tau.verify_checkout(tmp_path)


def test_native_bridge_passes_original_task_to_upstream_only(tmp_path, monkeypatch):
    with pytest.raises(PermissionError):
        tau.native_run(tmp_path, "6", None, None)
    task = SimpleNamespace(id="6", user_scenario="hidden-scenario", evaluation_criteria="gold")
    environment = MagicMock()
    environment.__file__ = str(tmp_path / "src/tau2/environment.py")
    environment.RETAIL_TASK_SET_PATH = tmp_path / "data/tau2/domains/retail/tasks.json"
    environment.get_tasks.return_value = [task]
    factory, user, orchestrator, simulate = MagicMock(), MagicMock(), MagicMock(), MagicMock()
    monkeypatch.setattr(tau, "verify_checkout", lambda root: {"ids": ["6"]})
    for name, obj in [
        ("tau2.domains.retail", SimpleNamespace(environment=environment)),
        ("tau2.orchestrator.orchestrator", SimpleNamespace(Orchestrator=orchestrator)),
        ("tau2.runner.simulation", SimpleNamespace(run_simulation=simulate)),
    ]:
        monkeypatch.setitem(sys.modules, name, obj)
    result = tau.native_run(tmp_path, "6", factory, user, allow_paid_simulation=True)
    assert result is simulate.return_value
    simulate.assert_called_once_with(orchestrator.return_value)
    assert orchestrator.call_args.kwargs["task"] is task
    assert set(factory.call_args.kwargs) == {"domain_policy", "tools"}
    assert user.call_args.kwargs["instructions"] == "hidden-scenario"


def test_import_preserves_reward_and_rejects_missing_duplicates(tmp_path):
    path = tmp_path / "results.json"
    good = {"task_id": "10", "reward_info": {"reward": 0.25}, "messages": ["do not export"]}
    path.write_text(json.dumps({"simulations": [good]}))
    selection = {"ids": ["10"]}
    report = tau.import_rewards(selection, path)
    assert report[0]["upstream_reward"] == 0.25 and "messages" not in str(report)
    for bad in [[], [good, good], [{"task_id": "10"}], [{"task_id": "11"}]]:
        path.write_text(json.dumps({"simulations": bad}))
        with pytest.raises(ValueError):
            tau.import_rewards(selection, path)
