"""Paired task execution independent of the domain, model and grading logic."""

from dataclasses import asdict
from time import perf_counter_ns

from .contracts import Benchmark, Environment, Metrics, Model, Prompt, digest
from .providers import Failed, Settings, invoke

MODES = ("llm_only", "v3_fallback", "v4_fallback")


def solve(env: Environment, model: Model, settings: Settings, request: str, trace: dict):
    history = ()
    for step in range(settings.max_steps):
        action = invoke(model, settings, Prompt(env.instructions, request, history), trace["calls"])
        if type(action) is not dict:
            raise Failed("malformed_action")
        if set(action) == {"answer"}:
            if not env.accept(action["answer"], history):
                raise Failed("invalid_answer")
            return action["answer"]
        if (
            set(action) != {"tool", "arguments"}
            or type(action["tool"]) is not str
            or type(action["arguments"]) is not dict
        ):
            raise Failed("malformed_action")
        event = {"step": step + 1, "action_hash": digest(action), "allowed": False, "denied": False}
        trace["tools"].append(event)
        start = perf_counter_ns()
        try:
            observation = env.execute(action["tool"], action["arguments"], request)
            denied = observation.get("denied") is True
            event.update(
                allowed=not denied, denied=denied, tool=action["tool"], observation=observation
            )
        except PermissionError:
            event["denied"] = True
            raise Failed("tool_denied") from None
        except Exception:  # noqa: BLE001 - never echo tool exception bodies
            raise Failed("tool_failed") from None
        finally:
            event["latency_ms"] = (perf_counter_ns() - start) / 1e6
        history += ({"action": action, "observation": observation},)
    raise Failed("step_limit")


def run_turn(
    env: Environment, mode: str, index: int, request: str, model: Model, settings: Settings
) -> dict:
    start = perf_counter_ns()
    trace = {
        "turn": index,
        "request_hash": digest(request),
        "route": None,
        "fallback": False,
        "calls": [],
        "tools": [],
        "answer": None,
        "failure": None,
    }
    try:
        if mode != "llm_only":
            route = env.route(index, request)
            trace["route"] = route
            if route["execution_attempted"]:
                if not route["validation_passed"] or not route["execution_success"]:
                    raise Failed("procedure_failed")
                trace["answer"] = route["result"]
                return trace
            trace["fallback"] = True
        trace["answer"] = solve(env, model, settings, request, trace)
    except Failed as exc:
        trace["failure"] = str(exc)
    except Exception:  # noqa: BLE001 - bound a failure to this task
        trace["failure"] = "environment_error"
    finally:
        trace["latency_ms"] = (perf_counter_ns() - start) / 1e6
    return trace


def run(
    benchmark: Benchmark,
    model: Model,
    settings: Settings,
    metrics: Metrics,
    modes: tuple[str, ...] = MODES,
) -> tuple[list[dict], dict]:
    if not modes or len(set(modes)) != len(modes) or not set(modes) <= set(MODES):
        raise ValueError("invalid mode selection")
    tasks = benchmark.load()
    if (
        not tasks
        or len({task.id for task in tasks}) != len(tasks)
        or any(not t.turns for t in tasks)
    ):
        raise ValueError("expected unique, nonempty tasks")
    config_hash = digest(asdict(settings))
    rows = []
    for task in tasks:
        initial = None
        for mode in modes:
            start = perf_counter_ns()
            env = benchmark.reset(task, mode)
            snapshot = env.fingerprint()
            if initial is not None and snapshot != initial:
                raise ValueError("paired reset mismatch")
            initial = snapshot
            turns = []
            for i, request in enumerate(task.turns, 1):
                turn = run_turn(env, mode, i, request, model, settings)
                turns.append(turn)
                if turn["failure"]:
                    break
            # Grade once, after all decisions. Never supply expected outcomes to the model.
            grade = benchmark.evaluate(task, env, turns)
            rows.append(
                {
                    "task_id": task.id,
                    "benchmark": benchmark.name,
                    "mode": mode,
                    "provider": model.name,
                    "settings_hash": config_hash,
                    "initial_state": snapshot,
                    "final_state": env.fingerprint(),
                    "turns": turns,
                    "grade": grade,
                    "latency_ms": (perf_counter_ns() - start) / 1e6,
                }
            )
    return rows, metrics(rows)
