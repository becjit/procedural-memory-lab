"""Gemini CLI stream-json. Each file represents one headless invocation."""

EVENTS = {"init", "message", "tool_use", "tool_result", "result", "error"}


def is_fragment(obj):
    # A partial stream may start at a tool result. Its status belongs to the tool.
    return (
        "timestamp" in obj
        and isinstance(obj.get("type"), str)
        and obj["type"] in EVENTS
        and not {"request_id", "request", "tools"}.intersection(obj)
    )


def stream_request(start, events, warnings, metadata_only):
    if not all(isinstance(start.get(k), str) and start[k] for k in ("session_id", "timestamp")):
        raise ValueError("missing stream header")
    row = {"session_id": start["session_id"], "model": start.get("model")}
    tools, pending, answer = {}, set(), []
    user_seen = terminal = tool_error = False
    for event in events:
        kind = event.get("type")
        if terminal or kind == "init" or kind not in EVENTS:
            raise ValueError("expected one Gemini CLI invocation per file")
        if kind == "message":
            if event.get("role") == "user":
                if user_seen:
                    raise ValueError("multiple user requests in one stream")
                user_seen = True
                if not metadata_only:
                    row["request"] = event.get("content")
            elif event.get("role") == "assistant" and not metadata_only:
                answer.append(event.get("content") or "")
        elif kind == "tool_use":
            key = event.get("tool_id")
            if not isinstance(key, str) or not key or key in tools:
                raise ValueError("missing or duplicate tool ID")
            answer.clear()  # Exclude commentary before the final tool call.
            pending.add(key)
            tools[key] = {"name": event.get("tool_name")}
            if not metadata_only:
                tools[key]["arguments"] = event.get("parameters")
        elif kind == "tool_result":
            key = event.get("tool_id")
            if key not in pending:
                raise ValueError("unmatched tool result")
            pending.remove(key)
            if event.get("status") != "success":
                tool_error = True
                warnings["gemini_tool_error"] += 1
            elif not metadata_only:
                tools[key]["observation"] = event.get("output")
        elif kind == "result":
            terminal = True
            stats = event.get("stats") or {}
            row["latency_ms"] = stats.get("duration_ms")
            for field in ("input_tokens", "output_tokens"):
                row[field] = stats.get(field)
            count = stats.get("tool_calls")
            if not pending and type(count) is int and count == len(tools):
                row["tools"] = list(tools.values())
            else:
                warnings["gemini_incomplete_tools"] += 1
            if event.get("status") == "error":
                row["status"] = "failed"
            elif event.get("status") == "success":
                row["answer"] = "".join(answer)
                if not tool_error and "tools" in row:
                    row["status"] = "success"
        elif kind == "error":
            warnings["gemini_error_event"] += 1
    if not user_seen:
        warnings["gemini_missing_request"] += 1
        return None
    if not terminal:
        warnings["gemini_missing_result"] += 1
    return row
