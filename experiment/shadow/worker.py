"""Interpret only a bounded copy rule. No generated Python or tool access."""

import json
import resource
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from learning.worker import restrict

SOURCES = {"find_user_id_by_email", "find_user_id_by_name_zip"}
FLAGS = {"order_reference", "email_lookup", "repeat_lookup", "multiple_user_turns"}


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
    spec, source, flags, uid = json.loads(sys.stdin.buffer.read(4097))
    if (
        set(spec) != {"sources", "target", "argument", "when"}
        or not isinstance(spec["sources"], list)
        or not set(spec["sources"]) <= SOURCES
        or not spec["sources"]
        or spec["target"] != "get_user_details"
        or spec["argument"] != "user_id"
        or not isinstance(spec["when"], dict)
        or len(spec["when"]) > 1
        or not set(spec["when"]) <= FLAGS
        or not isinstance(flags, dict)
        or set(flags) != FLAGS
        or any(type(v) is not bool for v in [*flags.values(), *spec["when"].values()])
        or not isinstance(uid, str)
        or not 1 <= len(uid) <= 96
        or not uid.isascii()
        or not uid.replace("_", "").isalnum()
    ):
        sys.exit(1)
    action = None
    if source in spec["sources"] and all(flags[k] == v for k, v in spec["when"].items()):
        action = [spec["target"], {spec["argument"]: uid}]
    print(json.dumps(action))


if __name__ == "__main__":
    main()
