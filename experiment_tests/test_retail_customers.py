"""Customer grouping tests use synthetic records only."""

import json

import pytest

from experiment.profile import retail_customers as customers
from experiment.profile import retail_study as study
from experiment.profile.__main__ import main
from experiment_tests.test_retail_study import trace


def test_linked_orders_and_customers_are_transitive():
    refs = {
        1: ({"first"}, {"o1"}),
        2: ({"first"}, {"o2"}),
        3: ({"second"}, {"o2"}),
        4: ({"third"}, {"o3"}),
        5: ({"fourth"}, {"o4"}),
    }
    parts = customers.partition(refs, [3], 2)
    assert parts == {"discovery": [1, 2, 3], "held_out": [4, 5]}
    assert customers.partition(dict(reversed(list(refs.items()))), [3], 2) == parts
    assert all(c["shared"] == 0 for c in customers.coverage(refs, parts).values())
    with pytest.raises(ValueError, match="no disjoint"):
        customers.partition(refs, [3], 3)


@pytest.mark.parametrize("accounts", [set(), {"customer-one", "customer-two"}])
def test_unresolved_or_conflicting_task_fails(accounts):
    with pytest.raises(ValueError, match="customer evidence"):
        customers.partition({0: (accounts, set())}, [], 1)


def test_references_include_orders_and_identity_but_ignore_judge_and_raw_data():
    row = trace()
    row["judge"] = {"text": "W1111111"}
    row["messages"][0]["content"] = "Where is #W2222222?"
    row["messages"][0]["raw_data"] = "W3333333"
    row["messages"][4]["content"] = json.dumps({"orders": ["#w4444444"]})
    users, orders = customers.references(row)
    assert users == {"private_0"}
    assert orders == {"W2222222", "W4444444", "PRIVATE"}
    row["messages"][2]["error"] = True
    row["messages"][2]["content"] = "bad_id"
    assert customers.references(row)[0] == users


def test_customer_study_reproducible_and_snapshot_checked(tmp_path, monkeypatch):
    src = tmp_path / "trials"
    src.mkdir()
    base = study.plan()
    first, linked = base["discovery"][0], base["held_out"][0]
    for trial in range(1, 4):
        with (src / f"trial_{trial}.jsonl").open("w") as stream:
            for task in range(114):
                row = trace(first if task == linked else task, trial)
                row["task_id"] = str(task)
                text = json.dumps(row).replace("#private", f"#W{task:07d}")
                stream.write(text + "\n")
    baseline = tmp_path / "original.json"
    base.update(files=study.trials(src)[1], plan_sha256=study.digest(study.PLAN))
    baseline.write_text(json.dumps(base))
    monkeypatch.setattr(customers, "BASELINE", baseline)
    out = tmp_path / "first"
    main(["customers-retail", str(src), "--output", str(out)])
    study_data = json.loads((out / "study.json").read_text())
    assert study_data["split"]["original_familiar"] == [linked]
    assert study_data["groups"]["original_unseen"]["identity"]["exact"] == 99
    assert study_data["groups"]["strict"]["identity"]["exact"] == 102
    assert study_data["groups"]["strict"]["next_action"]["tasks"] == 34
    assert study_data["split"]["strict_overlap"]["customers"]["shared"] == 0
    snapshot = out / "split.json"
    repeat = tmp_path / "repeat"
    customers.run(src, repeat, snapshot)
    for path in out.iterdir():
        assert path.read_bytes() == (repeat / path.name).read_bytes()
        assert "private_" not in path.read_text()
        assert "#W0" not in path.read_text()
    with pytest.raises(ValueError, match="split mismatch"):
        customers.run(src, tmp_path / "err", baseline)
    with (src / "trial_2.jsonl").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="input mismatch"):
        customers.run(src, tmp_path / "err")
