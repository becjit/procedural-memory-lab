"""Tiny interpreter for one Python expression. No Python VM execution of candidate code."""

import ast
import json
import resource
import sys


def restrict(event, args):
    if event in {"open", "import", "exec"} or event.startswith(
        ("os.", "socket.", "subprocess.", "ctypes.")
    ):
        raise PermissionError("operation denied")


def main():
    for key, limit in [
        (resource.RLIMIT_CPU, 1),
        (resource.RLIMIT_FSIZE, 0),
        (resource.RLIMIT_NOFILE, 8),
        (resource.RLIMIT_CORE, 0),
    ]:
        resource.setrlimit(key, (limit, limit))
    if sys.platform.startswith("linux"):
        resource.setrlimit(resource.RLIMIT_AS, (128 << 20, 128 << 20))
    sys.addaudithook(restrict)
    payload = json.loads(sys.stdin.buffer.read(4097))
    code = payload["source"]
    if not code.isascii() or len(code) > 256:
        sys.exit(1)
    # Interpret a single read projection. Reject everything outside this grammar.
    tree = ast.parse(code)
    (fn,) = tree.body
    if not isinstance(fn, ast.FunctionDef) or fn.name != "run" or fn.decorator_list or fn.returns:
        sys.exit(1)
    params = fn.args
    if (
        params.posonlyargs
        or params.defaults
        or params.kwonlyargs
        or params.vararg
        or params.kwarg
        or any(p.annotation for p in params.args)
        or [p.arg for p in params.args] != ["order_id", "get_order_details"]
    ):
        sys.exit(1)
    (ret,) = fn.body
    if not isinstance(ret, ast.Return) or not isinstance(ret.value, ast.Subscript):
        sys.exit(1)
    expr = ret.value
    call = expr.value
    if (
        not isinstance(expr.slice, ast.Constant)
        or expr.slice.value != "tracking"
        or not isinstance(call, ast.Call)
        or not isinstance(call.func, ast.Name)
        or call.func.id != "get_order_details"
        or call.args
    ):
        sys.exit(1)
    (arg,) = call.keywords
    if arg.arg != "order_id" or not isinstance(arg.value, ast.Name) or arg.value.id != "order_id":
        sys.exit(1)
    if "capability" not in payload:
        print("true")
        return
    args = {arg.arg: payload["parameters"][arg.value.id]}
    cap = payload["capability"]
    if cap["tool"] != call.func.id or cap["arguments"] != args:
        sys.exit(1)
    print(json.dumps(cap["observation"][expr.slice.value]))


if __name__ == "__main__":
    main()
