# Task board

`dspytools board` keeps a governed task ledger in SQLite (`DSPYTOOLS_BOARD_DB`, default `~/.config/dspytools/board/board.db`).

## Why
The agent needs somewhere durable to write plans, claim work and close items that is auditable: every mutation is recorded, and attribution cannot be spoofed by flags.

## Model
- `tasks` is current state: `id, title, plan_md, status, priority, owner_agent, claimed_by_run, parent_id, created_at, updated_at`.
- `task_events` is an append-only ledger: `task_id, kind, actor, run_id, depth, payload, created_at`. Triggers abort any UPDATE/DELETE on it, and tasks are never deleted.
- Status matrix:
  `open -> claimed|cancelled`, `claimed -> doing|blocked|done|cancelled|open`, `doing -> blocked|done|cancelled`, `blocked -> doing|cancelled|done`, `done`/`cancelled` terminal.

## Governance
- The actor comes from a contextvar (`use_actor`), not from CLI flags. Depth 0 is the owner; children may claim and edit their own tasks only, and `force` is owner-only.
- Owner stop (`owner_stop`) refuses writes while active; callers decide whether to swallow the error.
- Claims are atomic (`BEGIN IMMEDIATE` + conditional UPDATE): exactly one winner.

## Surfaces
- CLI: `dspytools board add|list|show|claim|release|note|status|next|stats`.
- MCP tools: `board_add`, `board_list`, `board_show`, `board_claim`, `board_note`, `board_status`, `board_next`, `board_stats`.

## Tests
`uv run --no-sync pytest tests/test_board.py -q`