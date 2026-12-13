"""Isolated allowlisted computation. Only a procedure ID and a state enum enter."""

import json
import resource
import sys


def restrict(event, args):
    if event == "open" or event.startswith(("socket.", "subprocess.", "os.", "ctypes.")):
        raise PermissionError("operation denied")


def main():
    resource.setrlimit(resource.RLIMIT_CPU, (1, 1))
    limit = 128 * 1024 * 1024
    if sys.platform.startswith("linux"):
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    sys.addaudithook(restrict)
    procedure, state = sys.argv[1:]
    if state not in ("pending", "processed", "delivered", "cancelled"):
        raise ValueError
    outputs = {
        "status": state,
        "return_check": state == "delivered",
        "cancel_check": state == "pending",
    }
    if sys.platform == "darwin" and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > limit:
        raise MemoryError
    print(json.dumps(outputs[procedure]))


if __name__ == "__main__":
    main()
