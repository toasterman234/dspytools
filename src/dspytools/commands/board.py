"""dspytools board - governed SQLite task board for the agent."""
from __future__ import annotations

import json

from dspytools.cli.rich_config import LLMCommand, LLMGroup, click
from dspytools.core import board


@click.group(name="board", cls=LLMGroup)
def board_cmd():
    """Governed task board: add, claim, note, work through, close."""


@board_cmd.command(name="add", cls=LLMCommand)
@click.argument("title")
@click.option("--plan", default="", help="Initial plan text")
@click.option("--priority", default=3, type=int, help="1 high .. 5 low")
@click.option("--parent", default=None, help="Parent task id")
def board_add(title, plan, priority, parent):
    """Add a task."""
    t = board.add(title, plan=plan, priority=priority, parent_id=parent)
    click.echo("  " + t["id"] + "  " + t["status"] + "  " + t["title"])


@board_cmd.command(name="list", cls=LLMCommand)
@click.option("--status", default=None, help="Comma-separated statuses")
@click.option("--owner", default=None, help="Owner agent name")
@click.option("--stale-hours", default=None, type=float, help="Only tasks untouched for this long")
@click.option("--json", "as_json", is_flag=True, default=False)
def board_list(status, owner, stale_hours, as_json):
    """List tasks."""
    rows = board.list_tasks(status=status, owner=owner, stale_hours=stale_hours)
    if as_json:
        click.echo(json.dumps(rows, indent=1))
        return
    for t in rows:
        click.echo("  %s  %-9s p%d  %-10s %s" % (t["id"], t["status"], t["priority"], t["owner_agent"] or "-", t["title"][:60]))
    click.echo("  " + str(len(rows)) + " task(s)")


@board_cmd.command(name="show", cls=LLMCommand)
@click.argument("task_id")
def board_show(task_id):
    """Show one task with its ledger."""
    t = board.show(task_id)
    click.echo("  " + t["id"] + "  " + t["status"] + "  " + t["title"])
    if t["plan_md"]:
        click.echo("  plan:")
        for line in t["plan_md"].splitlines():
            click.echo("    " + line)
    for e in t["events"]:
        click.echo("  - %s  %s  %s  %s" % (e["created_at"], e["kind"], e["actor"], (e["payload"] or "")[:80]))


@board_cmd.command(name="claim", cls=LLMCommand)
@click.argument("task_id")
def board_claim(task_id):
    """Claim a task for this run."""
    t = board.claim(task_id)
    click.echo("  claimed " + t["id"] + " by " + str(t["owner_agent"]))


@board_cmd.command(name="release", cls=LLMCommand)
@click.argument("task_id")
def board_release(task_id):
    """Release a claimed task."""
    t = board.release(task_id)
    click.echo("  released " + t["id"])


@board_cmd.command(name="note", cls=LLMCommand)
@click.argument("task_id")
@click.argument("text")
def board_note(task_id, text):
    """Append a note to a task plan."""
    board.note(task_id, text)
    click.echo("  noted on " + task_id)


@board_cmd.command(name="status", cls=LLMCommand)
@click.argument("task_id")
@click.argument("status")
@click.option("--force", is_flag=True, default=False, help="Owner-only override")
def board_status(task_id, status, force):
    """Change a task status."""
    t = board.set_status(task_id, status, force=force)
    click.echo("  " + t["id"] + "  " + t["status"])


@board_cmd.command(name="next", cls=LLMCommand)
def board_next():
    """Show the next task to work on (read-only)."""
    t = board.next_task()
    click.echo("  none" if t is None else "  %s  %-9s p%d  %s" % (t["id"], t["status"], t["priority"], t["title"][:60]))


@board_cmd.command(name="stats", cls=LLMCommand)
def board_stats():
    """Board counts."""
    click.echo("  " + json.dumps(board.stats()))
