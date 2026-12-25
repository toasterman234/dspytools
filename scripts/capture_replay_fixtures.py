"""Read-only capture of tool schemas and a frozen non-personal board snapshot."""

import json
import sqlite3
from pathlib import Path

from dspytools.core.setup import setup_dspy
from dspytools.mcp.loader import load_mcp_tools_sync

root = Path("/home/ubuntu/dspytools-ben-pa/data/discord-replay-20261225")
root.mkdir(parents=True, exist_ok=True)
setup_dspy()
_, tools = load_mcp_tools_sync("/home/ubuntu/.config/dspytools/gateway-mcp.json")
assert {t.name for t in tools} == {
    "skills",
    "search",
    "describe",
    "call",
    "execute",
    "resume",
}
(root / "meta-tools.json").write_text(
    json.dumps([{"name": t.name, "desc": t.desc, "args": t.args} for t in tools])
)
c = sqlite3.connect("file:/home/ubuntu/board-svc/board.db?mode=ro", uri=True)
c.row_factory = sqlite3.Row
tasks = [
    dict(row)
    for row in c.execute(
        "SELECT * FROM tasks WHERE archived_at IS NULL AND task_type NOT LIKE '%mode:personal%' "
        "ORDER BY priority,created_at"
    )
]
for task in tasks:
    task["events"] = [
        dict(row)
        for row in c.execute(
            "SELECT * FROM task_events WHERE task_id=? ORDER BY id", (task["id"],)
        )
    ]
(root / "board-snapshot.json").write_text(json.dumps(tasks))
print(
    f"Captured {len(tools)} schemas and {len(tasks)} frozen non-personal tasks; no board writes."
)
