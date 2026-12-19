"""Classify shell text for discovery only. No execution or authorization."""

import re
import shlex

from .claude import LOOKUPS, TOOLS

READ = "Inspection"
UNKNOWN = "Ambiguous"
WRITE = "Potential effects"


def shell(command):
    if not isinstance(command, str) or not command.strip():
        return "Unknown", UNKNOWN
    # A leading directory change often precedes the actual operation. The whole
    # command is still compound, so never mark such a sequence as an inspection.
    body = re.sub(
        r"""^\s*cd\s+(?:--\s+)?(?:"[^"]+"|'[^']+'|[^\s;&|]+)\s*(?:&&|;|\n)\s*""", "", command
    )
    try:
        words = shlex.split(body)
    except ValueError:
        return "Unknown", UNKNOWN
    if not words:
        return "Unknown", UNKNOWN
    # Report the leading family even if the complete expression is unsafe to interpret.
    complex_shell = bool(re.search(r"[;&|$()<>\x60\\\n{}]", command))
    while words and re.fullmatch(r"[A-Za-z_]\w*=.*", words[0]):
        words.pop(0)
        complex_shell = True
    if not words:
        return "Unknown", UNKNOWN
    exe, *args = words
    if "/" in exe:
        complex_shell = True
        exe = exe.rsplit("/", 1)[-1]
    if exe == "git" and args[:1] == ["-C"]:
        args = args[2:]
    sub = args[0] if args else ""
    family, effect = "Unknown", UNKNOWN
    if exe == "git":
        if sub in {"status", "log", "show", "diff", "rev-parse", "ls-files"}:
            family, effect = "Git " + sub, READ
            if any(
                a.startswith(
                    (
                        "--output",
                        "--exec",
                        "--ext-diff",
                        "--textconv",
                        "--config",
                        "--open-files",
                        "-O",
                    )
                )
                for a in args
            ):
                effect = UNKNOWN
        else:
            family, effect = "Git other", WRITE
    elif exe in {"tail", "head", "cat", "ls", "wc", "pwd", "stat", "grep", "rg"}:
        family, effect = exe, READ
        if any(a.startswith(("--pre", "--hostname-bin", "--output", "--file=")) for a in args):
            effect = UNKNOWN
    elif exe == "find":
        family, effect = "File search", UNKNOWN
    elif exe in {"pytest", "py.test", "jest", "vitest", "ctest"} or (
        exe
        in {
            "npm",
            "npx",
            "yarn",
            "pnpm",
            "go",
            "cargo",
            "flutter",
            "python",
            "python3",
            "python3.11",
            "make",
            "uv",
            "gradlew",
        }
        and any(
            a in {"test", "pytest", "jest", "vitest", "unittest"} or a.startswith("test-")
            for a in args[:4]
        )
    ):
        family, effect = "Tests", WRITE
    elif exe in {"npm", "yarn", "pnpm", "pip", "pip3", "uv", "brew", "poetry"} and sub in {
        "install",
        "add",
        "sync",
        "update",
        "uninstall",
        "remove",
    }:
        family, effect = "Dependencies", WRITE
    elif (
        exe
        in {
            "make",
            "cmake",
            "docker",
            "kubectl",
            "terraform",
            "gradlew",
            "xcodebuild",
            "cargo",
            "flutter",
            "gradle",
        }
        or sub in {"build", "deploy"}
        or args[:2] == ["run", "build"]
    ):
        family, effect = "Build or deployment", WRITE
    elif exe in {"curl", "wget", "http", "gh", "ssh", "scp"}:
        family, effect = "Network or API", WRITE
    elif exe in {
        "rm",
        "mv",
        "cp",
        "mkdir",
        "chmod",
        "touch",
        "tee",
        "patch",
        "truncate",
        "ln",
        "rmdir",
    }:
        family, effect = "File mutation", WRITE
    elif re.fullmatch(r"python[23](?:\.\d+)?", exe) or exe in {
        "bash",
        "sh",
        "zsh",
        "node",
        "python",
        "python3",
        "python3.11",
        "ruby",
        "perl",
        "awk",
        "sed",
    }:
        family = "Script"
    if family == "Unknown" and exe == "cd":
        family = "Directory change"
    if complex_shell and effect == READ:
        effect = UNKNOWN
    if re.search(r"(^|[^<])>", command):
        effect = WRITE
    return family, effect


def operation(tool):
    name = tool.get("name")
    if name == "Bash":
        return shell((tool.get("input") or {}).get("command"))
    if name in LOOKUPS:
        return name, READ
    if name in {"Write", "Edit", "MultiEdit", "NotebookEdit", "TaskStop", "WebSearch", "WebFetch"}:
        return name, WRITE
    return name if name in TOOLS else "Other", UNKNOWN
