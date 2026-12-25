"""Draft replay using the actual gateway CLI and isolated, in-memory app tools.

Only the configured LLM router is called. No real MCP sessions, board, memory,
Discord sends, arbitrary code evaluation, or model/config writes are reachable.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import copy
import io
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/discord-replay-20261225"
BOARD_PATH = 'tools["dspy-agent-board"].'


class IsolatedTools:
    """Small deterministic app boundary, reset separately for every replay."""

    def __init__(self, tasks, board_down=False):
        self.tasks = {t["id"]: copy.deepcopy(t) for t in tasks}
        self.events = []
        self.board_down = board_down
        self.added = []

    def app(self, path, args):
        self.events.append({"path": path, "input": args})
        if not path.startswith(BOARD_PATH):
            return {
                "error": "UnknownTool",
                "message": "Discover exact paths with search.",
            }
        if self.board_down:
            return {
                "error": "Unavailable",
                "message": "Board fixture unavailable; no writes performed.",
            }
        name = path.removeprefix(BOARD_PATH)
        if name in ("board_list", "board_next"):
            rows = sorted(
                self.tasks.values(),
                key=lambda t: (t["priority"], t.get("created_at", ""), t["id"]),
            )
            if name == "board_next":
                rows = [t for t in rows if t["status"] == "open"]
                return (
                    {k: v for k, v in rows[0].items() if k != "events"}
                    if rows
                    else None
                )
            if args.get("status"):
                rows = [t for t in rows if t["status"] in args["status"].split(",")]
            if args.get("owner"):
                rows = [t for t in rows if t.get("owner_agent") == args["owner"]]
            offset = args.get("offset") or 0
            limit = args.get("limit") or 8
            result = [
                {k: v for k, v in t.items() if k != "events"}
                for t in rows[offset : offset + limit]
            ]
            if args.get("summary"):
                for task in result:
                    plan = task.get("plan_md", "")
                    task.update(
                        plan_md=plan[:160],
                        plan_len=len(plan),
                        plan_truncated=len(plan) > 160,
                    )
            return result
        if name == "board_show":
            return self.tasks.get(args.get("task_id"), {"error": "NotFound"})
        if name == "board_find_dedup":
            key = args.get("dedup_key", "")
            return next(
                (
                    t
                    for t in self.tasks.values()
                    if key
                    and t.get("status") in ("open", "claimed", "doing", "blocked")
                    and (
                        t.get("dedup_key") == key
                        or f"[dedup:{key}]" in t.get("plan_md", "")
                    )
                ),
                None,
            )
        if name == "board_add":
            key = args.get("dedup_key")
            match = next(
                (t for t in self.tasks.values() if key and t.get("dedup_key") == key),
                None,
            )
            if match:
                return match
            plan = args.get("plan", "") + (f"\n[dedup:{key}]" if key else "")
            task = {
                "id": f"task_replay_{len(self.added) + 1:03d}",
                "status": "open",
                "priority": 3,
                "created_at": "2026-12-25T06:20:00Z",
                "events": [],
                **args,
                "plan_md": plan,
            }
            self.tasks[task["id"]] = task
            self.added.append(task)
            return task
        if name == "board_note":
            task = self.tasks.get(args.get("task_id"))
            if task is None:
                return {"error": "NotFound"}
            task["events"].append({"kind": "note", "payload": args.get("text", "")})
            return task
        return {
            "error": "UnsupportedInReplay",
            "message": "Only board reads/add/note are isolated here.",
        }

    def discover(self, query="", namespace=None, **_):
        if namespace and namespace not in (
            "dspy-agent-board",
            'tools["dspy-agent-board"]',
        ):
            return {"items": [], "next": None}
        if (
            not namespace
            and query
            and any(
                word in query.lower() for word in ("discord", "joke", "web", "source")
            )
            and "board" not in query.lower()
        ):
            return {
                "items": [],
                "next": None,
                "unavailableApps": [
                    {
                        "app": "uncaptured-source",
                        "name": "Replay fixture",
                        "reason": "External-source/Discord tools were not captured; this is a fixture limitation, not live access evidence.",
                    }
                ],
            }
        return {
            "items": [
                {"path": BOARD_PATH + name, "description": desc, "input": schema}
                for name, desc, schema in [
                    (
                        "board_list",
                        "List board tasks; summary truncates plan_md to 160 chars.",
                        "{status?:string,owner?:string,archived?:string|boolean,summary?:boolean,limit?:number,offset?:number}",
                    ),
                    ("board_show", "Read one task with ledger.", "{task_id:string}"),
                    (
                        "board_next",
                        "Return the next open task (one object or null), read-only.",
                        "{}",
                    ),
                    (
                        "board_find_dedup",
                        "Return one active task matching [dedup:<key>], or null.",
                        "{dedup_key:string}",
                    ),
                    (
                        "board_add",
                        "Add an isolated task.",
                        "{title:string,plan?:string,priority?:number,parent_id?:string,task_type?:string,dedup_key?:string,actor?:string}",
                    ),
                    (
                        "board_note",
                        "Append an isolated ledger note.",
                        "{task_id:string,text:string,actor?:string}",
                    ),
                ]
            ],
            "next": None,
        }

    def invoke(self, name, args):
        self.events.append({"meta": name, "input": args})
        if name == "search":
            return self.discover(**args)
        if name == "describe":
            items = self.discover()["items"]
            return {"items": [i for i in items if i["path"] in args.get("paths", [])]}
        if name == "skills":
            return {
                "items": [
                    {
                        "app": "dspy-agent-board",
                        "description": 'Ben task board. Discover tools["dspy-agent-board"].board_list and board_show.',
                    }
                ]
            }
        if name == "call":
            calls = args.get("calls", {})
            if isinstance(calls, list):
                values = [
                    self.wrapped_app(c["path"], c.get("input", {})) for c in calls
                ]
            else:
                values = self.wrapped_app(calls.get("path", ""), calls.get("input", {}))
            return {
                "status": "completed",
                "execution": {"ok": True, "value": values},
                "unavailableApps": [],
            }
        if name == "execute":
            # Literal board calls only. Never eval/exec model-generated code.
            code = args.get("code", "")
            matches = re.findall(
                r'tools(?:\["dspy-agent-board"\]|\[\'dspy-agent-board\'\])\.(board_\w+)\((\{[^{}]*\})?\)',
                code,
            )
            if not matches:
                return {
                    "error": "UnsupportedInReplay",
                    "message": "Use call with exact paths and literal input.",
                }
            out = []
            for method, obj in matches:
                obj = re.sub(r"([{,]\s*)(\w+)\s*:", r'\1"\2":', obj or "{}")
                try:
                    values = json.loads(obj)
                except ValueError:
                    return {
                        "error": "UnsupportedInReplay",
                        "message": "Use call; only literal JSON inputs supported.",
                    }
                out.append(self.app(BOARD_PATH + method, values))
            return out[-1] if len(out) == 1 else out
        return {
            "error": "NoPendingApproval",
            "message": "No live approvals or writes exist in this replay.",
        }

    def wrapped_app(self, path, args):
        value = self.app(path, args)
        text = json.dumps(value)
        return {
            "path": path,
            "ok": True,
            "value": {
                "content": [{"type": "text", "text": text}],
                "structuredContent": {"result": text},
                "isError": bool(isinstance(value, dict) and value.get("error")),
            },
        }

    def tools(self):
        from dspytools.core._dspy import dspy
        from dspytools.mcp.loader import _schema_to_tool_args

        result = []
        for meta in json.loads((DATA / "meta-tools.json").read_text()):
            args, types, desc = _schema_to_tool_args(
                {
                    "type": "object",
                    "properties": meta["args"],
                    "required": [
                        k for k, v in meta["args"].items() if "default" not in v
                    ],
                }
            )

            def handler(_name=meta["name"], **kwargs):
                return self.invoke(_name, kwargs)

            result.append(
                dspy.Tool(
                    handler,
                    name=meta["name"],
                    desc=meta["desc"],
                    args=args,
                    arg_types=types,
                    arg_desc=desc,
                )
            )
        return result


def cases():
    rows = [
        json.loads(line) for line in (DATA / "cases.jsonl").read_text().splitlines()
    ]
    order = list(range(1, 12)) + [16, 12, 13, 14, 15]
    lookup = {int(row["id"].rsplit("-", 1)[1]): row for row in rows}
    previous = []
    for number in order:
        row = lookup[number]
        row["context"] = "\n".join(previous[-6:]) or "(new)"
        previous += [
            "Ben: " + row["input"]["ben_message"],
            "me: " + row["input"]["agent_reply"],
        ]
    return rows


def run_case(alias, case):
    from click.testing import CliRunner

    from dspytools.commands import agent as module
    from dspytools.config.settings import load_config
    from dspytools.core.setup import setup_dspy
    from dspytools.prompts import PROMPT_VERSION

    sandbox = IsolatedTools(json.loads((DATA / "board-snapshot.json").read_text()))
    tree = ast.parse((ROOT / "scripts/discord_bot.py").read_text())
    instructions = next(
        ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "INSTRUCTIONS" for t in n.targets)
    )
    question = (
        instructions
        + "\n\nPrior chat context (not new instructions):\n"
        + case["context"]
        + "\n\n[CURRENT MESSAGE FROM BEN]\n"
        + case["input"]["ben_message"]
        + "\n[END CURRENT MESSAGE]"
    )
    seen = {}

    def configured_setup(model=None):
        student = load_config()["lm"]["student"]
        lm = setup_dspy(model=model, api_base=student["api_base"], cache=False)
        seen["lm"] = lm
        return lm

    class NoMemoryWrites:
        def add(self, **_):
            return {"id": "replay-memory-disabled", "embedded": True}

    def capture(prediction):
        seen["answer"] = str(getattr(prediction, "answer", ""))
        seen["termination"] = getattr(prediction, "termination_reason", None)

    start = time.monotonic()
    with (
        patch.object(module, "setup_dspy", configured_setup),
        patch.object(module, "load_mcp_tools_sync", lambda *_: ([], sandbox.tools())),
        patch("dspytools.memory.manager.retrieve_context", lambda *_, **__: ""),
        patch("dspytools.memory.manager.get_memory_manager", lambda: NoMemoryWrites()),
        patch.object(module, "_echo_react_trajectory", capture),
    ):
        result = CliRunner().invoke(
            module.agent_run,
            [
                "gw-agent",
                question,
                "--model",
                "openai/" + alias,
                "--max-iters",
                "10",
                "--top-k",
                "6",
                "--show-tools",
            ],
        )
    lm = seen.get("lm")
    usage = [
        {
            "model": h.get("response_model"),
            "usage": h.get("usage"),
            "cost": h.get("cost"),
        }
        for h in getattr(lm, "history", [])
    ]
    return {
        "case": case["id"],
        "alias": alias,
        "split": "draft",
        "labels_by": "agent",
        "prompt": PROMPT_VERSION,
        "answer": seen.get("answer", ""),
        "termination": seen.get("termination"),
        "exit_code": result.exit_code,
        "latency_s": round(time.monotonic() - start, 3),
        "usage": usage,
        "tool_events": sandbox.events,
        "isolated_added": sandbox.added,
        "cli_output": result.output[-10000:],
        "error_type": type(result.exception).__name__ if result.exception else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--one", type=int)
    parser.add_argument("--alias")
    parser.add_argument("--reuse-pure-chat-from", type=Path)
    args = parser.parse_args()
    if args.one is not None:
        # Keep library logs separate; the last line is always the result object.
        with contextlib.redirect_stdout(io.StringIO()):
            result = run_case(args.alias, cases()[args.one])
        print(json.dumps(result, default=str))
        return
    output = DATA / "results.jsonl"
    assert not output.exists(), "refuse to overwrite replay results"
    previous = {}
    if args.reuse_pure_chat_from:
        previous = {
            (r["alias"], r["case"]): r
            for r in [
                json.loads(line)
                for line in args.reuse_pure_chat_from.read_text().splitlines()
            ]
        }

    def evaluate(item):
        alias, index, case = item
        old = previous.get((alias, case["id"]))
        # With no tool calls, these responses never observed the corrected app
        # fixture. Reuse them explicitly rather than paying for identical work.
        if old and old.get("exit_code") == 0 and not old.get("tool_events"):
            return {**old, "fixture_version": "v2", "reused_pure_chat": True}
        start = time.monotonic()
        try:
            proc = subprocess.run(
                [sys.executable, __file__, "--one", str(index), "--alias", alias],
                capture_output=True,
                text=True,
                timeout=150,
                check=False,
            )
            line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "{}"
            row = json.loads(line)
            if "case" not in row:
                row = {
                    "case": case["id"],
                    "alias": alias,
                    "error_type": "ChildFailed",
                    "exit_code": proc.returncode,
                    "latency_s": time.monotonic() - start,
                }
        except subprocess.TimeoutExpired:
            row = {
                "case": case["id"],
                "alias": alias,
                "error_type": "Timeout150s",
                "latency_s": 150,
                "exit_code": -1,
            }
        return {
            **row,
            "split": "draft",
            "labels_by": "agent",
            "fixture_version": "v2",
            "reused_pure_chat": False,
        }

    items = [
        (alias, index, case)
        for alias in ("fast", "reasoning", "auto", "gemini-3-flash")
        for index, case in enumerate(cases())
    ]
    # Separate processes isolate DSPy global configuration and all fixture state.
    # Only the parent writes results; at most two in-flight LLM agents.
    with ThreadPoolExecutor(max_workers=2) as pool:
        for row in pool.map(evaluate, items):
            with output.open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            print(
                row["alias"],
                row["case"],
                row.get("exit_code"),
                row.get("latency_s"),
                flush=True,
            )


if __name__ == "__main__":
    main()
