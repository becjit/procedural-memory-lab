"""Read OTLP/JSON span exports. Correlate spans across files before counting calls."""

import json

MODEL_OPS = {"chat", "text_completion", "generate_content", "embeddings"}


def decode(value):
    if "kvlistValue" in value:
        return {p["key"]: decode(p["value"]) for p in value["kvlistValue"].get("values", [])}
    if "arrayValue" in value:
        return [decode(v) for v in value["arrayValue"].get("values", [])]
    if "intValue" in value:
        return int(value["intValue"])
    for key in ("stringValue", "boolValue", "doubleValue"):
        if key in value:
            return value[key]


def attributes(span):
    return {
        a["key"]: decode(a["value"])
        for a in span.get("attributes", [])
        if a["key"].startswith(("gen_ai.", "pm."))
    }


def message(value, role):
    items = value
    if isinstance(value, str):
        try:
            items = json.loads(value)
        except ValueError:
            return value
    if isinstance(items, list):
        for item in reversed(items):
            if not isinstance(item, dict) or item.get("role") != role:
                continue
            if isinstance(item.get("content"), str):
                return item["content"]
            parts = item.get("parts", [])
            if isinstance(parts, list):
                return " ".join(
                    p["content"]
                    for p in parts
                    if isinstance(p, dict)
                    and p.get("type") == "text"
                    and isinstance(p.get("content"), str)
                )


def otlp_rows(groups, skipped):
    for tid, spans in groups.items():
        ordered = sorted(
            spans.values(), key=lambda s: (int(s.get("startTimeUnixNano", 0)), s["spanId"])
        )
        roots = [s for s in ordered if not s.get("parentSpanId")]
        root = roots[0] if len(roots) == 1 else {}
        top = attributes(root)
        models, tools, times = [], [], []
        for span in ordered:
            a = attributes(span)
            op = a.get("gen_ai.operation.name")
            if op == "execute_tool" or ("gen_ai.tool.name" in a and not op):
                times.append(int(span.get("startTimeUnixNano", 0)))
                tools.append(
                    {
                        "name": a.get("gen_ai.tool.name"),
                        "arguments": a.get("gen_ai.tool.call.arguments"),
                        "observation": a.get("gen_ai.tool.call.result"),
                    }
                )
            elif op in MODEL_OPS:
                models.append(a)
        if not (models or tools or top.get("gen_ai.operation.name") == "invoke_agent"):
            skipped["unrelated_trace"] += 1
            continue
        if len(roots) != 1:
            skipped["ambiguous_trace_root"] += 1
        if len(times) > 1 and (not all(times) or len(set(times)) < len(times)):
            skipped["ambiguous_tool_order"] += 1
            tools = None
        code = root.get("status", {}).get("code")
        state = {
            1: "success",
            2: "failed",
            "STATUS_CODE_OK": "success",
            "STATUS_CODE_ERROR": "failed",
        }.get(code, "unknown")
        first = models[0] if models else {}
        last = models[-1] if models else {}
        row = {
            "request_id": tid,
            "session_id": top.get("gen_ai.conversation.id"),
            "provider": first.get("gen_ai.provider.name"),
            "model": first.get("gen_ai.request.model"),
            "request": message(
                top.get("gen_ai.input.messages") or first.get("gen_ai.input.messages"), "user"
            ),
            "answer": message(
                top.get("gen_ai.output.messages") or last.get("gen_ai.output.messages"), "assistant"
            ),
            "tools": tools or None,
            "model_calls": len(models) or None,
            "status": state,
            "cost_usd": top.get("pm.cost_usd"),
            "cost_kind": top.get("pm.cost_kind", "reported"),
            "authorization": top.get("pm.authorized"),
            "policy_version": top.get("pm.policy_version"),
            "read_only": top.get("pm.read_only"),
        }
        if root.get("endTimeUnixNano") and root.get("startTimeUnixNano"):
            row["latency_ms"] = (
                int(root["endTimeUnixNano"]) - int(root["startTimeUnixNano"])
            ) / 1e6
        for key in ("input_tokens", "output_tokens"):
            values = [a.get("gen_ai.usage." + key) for a in models]
            if values and all(type(v) is int and v >= 0 for v in values):
                row[key] = sum(values)
        yield row
