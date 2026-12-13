"""Optional upstream reference. Never run a paid simulator during a smoke test."""

import hashlib
import json
import math
import subprocess
from pathlib import Path

from .retail import frozen


def verify_checkout(root: Path) -> dict:
    manifest = frozen("retail.json")
    ref = manifest["reference"]
    ids = [task["id"] for task in manifest["tasks"]]

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    if git("rev-parse", "HEAD") != ref["commit"] or git(
        "status", "--porcelain", "--", "data/tau2", "src/tau2"
    ):
        raise ValueError("requires a clean pinned tau2 checkout")
    data = root / "data/tau2"
    frame = json.loads((data / "benchmarks/text.json").read_bytes())
    subset = (data / "task_subsets/retail_50.json").read_bytes()
    cell = next(
        (c for c in frame["cells"] if c["domain"] == "retail" and c["language"] == "en"), {}
    )
    if (
        frame["benchmark_version"] != ref["frame"]
        or frame["revision"] != ref["revision"]
        or cell.get("binding_revision") != ref["binding_revision"]
        or frame["task_subsets"]["retail"]
        != {"name": ref["subset"], "sha256": ref["subset_sha256"]}
        or hashlib.sha256(subset).hexdigest() != ref["subset_sha256"]
        or not set(ids) <= set(json.loads(subset)["task_ids"])
    ):
        raise ValueError("release or task subset mismatch")
    retail = data / "domains/retail"
    tasks = json.loads((retail / "tasks.json").read_bytes())
    if not all(sum(t["id"] == i for t in tasks) == 1 for i in ids):
        raise ValueError("pilot IDs missing or duplicated")
    return {
        "reference": ref,
        "ids": ids,
        "files": {
            name: hashlib.sha256((retail / name).read_bytes()).hexdigest()
            for name in ("tasks.json", "policy.md", "db.json")
        },
    }


def import_rewards(selection: dict, path: Path) -> list[dict]:
    """Project an already scored upstream Results export, without re-grading it."""
    results = json.loads(path.read_bytes())
    sims = results["simulations"]
    if len(sims) != len(selection["ids"]) or {s["task_id"] for s in sims} != set(selection["ids"]):
        raise ValueError("expected one native simulation per frozen ID")
    report = []
    for sim in sims:
        reward = (sim.get("reward_info") or {}).get("reward")
        if type(reward) not in (float, int) or not math.isfinite(reward):
            raise ValueError("missing upstream reward")
        report.append(
            {
                "task_id": sim["task_id"],
                "upstream_reward": reward,
                "kind": "unverified_import_subset",
            }
        )
    return report


def native_run(
    root: Path,
    task_id: str,
    agent_factory,
    user_factory,
    *,
    allow_paid_simulation: bool = False,
    seed: int = 42,
):
    """Run one authorized native episode. Only the native user gets the scenario."""
    if not allow_paid_simulation:
        raise PermissionError("native simulator and semantic judge require separate approval")
    selection = verify_checkout(root)
    if task_id not in selection["ids"]:
        raise ValueError("outside frozen selection")
    from tau2.domains.retail import environment
    from tau2.orchestrator.orchestrator import Orchestrator
    from tau2.runner.simulation import run_simulation

    if (
        not Path(environment.__file__).resolve().is_relative_to((root / "src/tau2").resolve())
        or Path(environment.RETAIL_TASK_SET_PATH).resolve()
        != (root / "data/tau2/domains/retail/tasks.json").resolve()
    ):
        raise ValueError("use the pinned editable checkout and its data")
    task = next(t for t in environment.get_tasks("base") if t.id == task_id)
    env = environment.get_environment()
    agent = agent_factory(tools=env.get_tools(), domain_policy=env.get_policy())
    user = user_factory(instructions=task.user_scenario, tools=env.get_user_tools())
    orchestrator = Orchestrator(
        domain="retail", agent=agent, user=user, environment=env, task=task, seed=seed
    )
    # Keep upstream defaults, strict replay, task reward basis and communication judge.
    return run_simulation(orchestrator)
