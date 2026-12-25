"""dspytools agent — Create, list, run ReAct agents with MCP tools.

Tool Loading Strategy
─────────────────────
MCP servers (git-mcp, mlflow, etc.) expose 50+ tools. Qwen 3B has only 8K
context and tool descriptions consume ~5.5K tokens alone. To stay within
budget, `agent run` uses BM25 relevance ranking to select only the top-k
most relevant tools for each question, instead of loading everything.

Architecture
────────────
1. `agent new` — saves agent config with all tool metadata (not just names)
2. `agent run` — loads full tool pool, ranks by BM25 against the question,
   passes only top-k to ReAct. The agent never sees irrelevant tools.
3. BM25 ranker is a lightweight `_rank_tools()` function in this module
   (no numpy dependency). It tokenizes tool names + descriptions and scores
   against the question tokens using standard BM25 with k1=1.2, b=0.75.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from dspytools.cli.rich_config import LLMCommand, LLMGroup, click
from dspytools.config.settings import agents_dir, data_dir
from dspytools.core._io import read_json, write_json
from dspytools.core.child_runs import ChildRunRegistry
from dspytools.core.hooks import (
    BudgetPool,
    CallbackHook,
    EventRecorder,
    read_events,
)
from dspytools.core.setup import setup_dspy
from dspytools.core.subagents import (
    ChildScheduler,
    SpawnTask,
    make_scoped_call,
    mutating_tools,
    split_child_tools,
)
from dspytools.mcp.loader import load_mcp_tools_sync

# ── BM25 Tool Ranker ──────────────────────────────────────────────────────

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_-]+")


def _tokenize(text: str) -> list[str]:
    """Tokenize text into lowercased alphanumeric tokens."""
    return _TOKEN_RE.findall(text.lower())


def _build_tool_index(tools: list[Any]) -> dict[str, dict[str, Any]]:
    """Build an index of tool name → {tokens, tf} for BM25 scoring."""
    index: dict[str, dict[str, Any]] = {}
    for t in tools:
        text = f"{t.name} {t.desc}"
        tokens = _tokenize(text)
        index[t.name] = {
            "tokens": tokens,
            "tf": Counter(tokens),
            "tool": t,
        }
    return index


def _rank_tools(
    query: str,
    tools: list[Any],
    k: int = 5,
    k1: float = 1.2,
    b: float = 0.75,
) -> list[tuple[Any, float]]:
    """Rank tools by BM25 relevance to the query string.

    Returns top-k (tool, score) tuples, best-first.
    """
    if not query or not tools:
        return [(t, 0.0) for t in tools[:k]]

    index = _build_tool_index(tools)
    query_tokens = _tokenize(query)
    if not query_tokens:
        return [(t, 0.0) for t in tools[:k]]

    N = len(index)
    avg_len = sum(v["tf"].total() for v in index.values()) / max(N, 1)

    scores: list[tuple[Any, float]] = []
    for entry in index.values():
        dl = len(entry["tokens"])
        tf = entry["tf"]
        q_set = set(query_tokens)

        doc_score = 0.0
        for qt in q_set:
            tft = tf.get(qt, 0)
            if tft == 0:
                continue
            df = sum(1 for v in index.values() if qt in v["tokens"])
            idf = math.log((N - df + 0.5) / (df + 0.5) + 1.0)
            doc_score += (
                idf * (tft * (k1 + 1)) / (tft + k1 * (1 - b + b * dl / max(avg_len, 1)))
            )

        scores.append((entry["tool"], doc_score))

    scores.sort(key=lambda x: -x[1])
    return scores[:k]


# ── Subagent helpers ──────────────────────────────────────────────────────


def _default_mcp_config() -> str:
    """Gateway config when Executor was authorized, else the project .mcp.json."""
    from dspytools.mcp.auth import gateway_config_path

    gateway = gateway_config_path()
    return str(gateway) if gateway.exists() else ".mcp.json"


def _check_child_tool_scope(child_tools: tuple[str, ...]) -> None:
    """Refuse `execute` together with scoped paths - execute bypasses the scope."""
    has_paths = any(("[" in n) or ("." in n) for n in child_tools)
    if has_paths and "execute" in child_tools:
        raise click.ClickException(
            "  --child-tool execute cannot be combined with scoped tool paths; "
            "name the exact Executor paths instead"
        )


def _child_mlflow_observer():
    """Return a ChildScheduler observer that logs child runs to MLflow.

    Returns None when tracking is disabled, so fan-out keeps working with
    ``DSPYTOOLS_MLFLOW=0`` or an unreachable backend.
    """
    from dspytools.core.mlflow_tracker import get_tracker

    tracker = get_tracker()
    return None if tracker.disabled else tracker.log_child_run


def _check_child_write_policy(
    child_tools: tuple[str, ...], *, allow_child_writes: bool
) -> tuple[str, ...]:
    """Return the mutating child tools, refusing them unless owner-approved."""
    mutating = mutating_tools(child_tools)
    if mutating and not allow_child_writes:
        raise click.ClickException(
            "  child tools would allow writes ("
            + ", ".join(mutating)
            + "); pass --allow-child-writes to approve"
        )
    return mutating


def _lm_history_cost(before: int) -> float:
    """Approximate cost of LM calls made since `before` (shared-history caveat)."""
    from dspytools.core._dspy import dspy

    lm = getattr(dspy.settings, "lm", None)
    entries = list(getattr(lm, "history", []) or [])[before:]
    total = 0.0
    for entry in entries:
        try:
            total += float(entry.get("cost") or 0.0)
        except (TypeError, ValueError, AttributeError):
            continue
    return total


def _make_child_runner(
    *,
    mcp_config: str,
    allowed_tools: tuple[str, ...],
    max_iters: int,
    hooks: tuple = (),
):
    """Build the read-only child runner used by spawn_subagent/spawn_many.

    Children load only the MCP tools named in `allowed_tools` (default none),
    so a child cannot mutate anything unless the owner names a tool. The DSPy
    callback bridge turns the child's LM/tool calls into hook events.
    """

    def runner(task: SpawnTask, run) -> tuple[str, float]:
        from dspytools.core._dspy import dspy
        from dspytools.core.hooks import make_dspy_callback_bridge

        _sessions, pool = load_mcp_tools_sync(mcp_config)
        meta = {t.name: t for t in pool}
        meta_names, scoped_paths = split_child_tools(allowed_tools, tuple(meta))
        tools = [meta[n] for n in meta_names if n in meta]
        if scoped_paths:
            if "call" not in meta:
                raise RuntimeError(
                    "scoped child tools need the gateway's 'call' tool"
                )
            tools.append(
                dspy.Tool(
                    make_scoped_call(meta["call"], scoped_paths),
                    name="call",
                    desc=(
                        "Call one of the Executor tools this child may use "
                        f"({len(scoped_paths)}): " + ", ".join(scoped_paths[:8])
                    ),
                )
            )
        child = dspy.ReAct(
            "question -> answer",
            tools=tools,
            max_iters=min(task.max_iters, max_iters),
        )
        lm = getattr(dspy.settings, "lm", None)
        before = len(getattr(lm, "history", []) or [])
        bridge = make_dspy_callback_bridge(run_id=run.id, hooks=hooks)
        callbacks = [*(getattr(dspy.settings, "callbacks", None) or []), bridge]
        with dspy.context(callbacks=callbacks):
            result = child(question=task.brief)
        spent = _lm_history_cost(before)
        answer = getattr(result, "answer", None)
        if answer in (None, ""):
            raise RuntimeError(
                "child terminated without an answer: "
                f"{getattr(result, 'termination_reason', 'unknown')}"
            )
        return str(answer), spent

    return runner


def _make_spawn_tools(
    *, scheduler: ChildScheduler, parent_id: str, allow_writes: bool = False
) -> list:
    """Build the spawn_subagent/spawn_many dspy.Tools for the parent agent."""
    import json as _json

    from dspytools.core._dspy import dspy

    def spawn_subagent(brief: str, role: str = "scout", budget_usd: float = 0.10) -> str:
        """Spawn one read-only child agent on an independent brief; returns result JSON."""
        res = scheduler.spawn_many(
            [SpawnTask(brief=brief, role=role, budget_usd=budget_usd)],
            parent_id=parent_id,
            allow_writes=allow_writes,
        )[0]
        return _json.dumps(
            {"run_id": res.run_id, "ok": res.ok, "result": res.result, "error": res.error}
        )

    def spawn_many(tasks: str, max_parallel: int = 2) -> str:
        """Spawn 2-4 read-only children in parallel. tasks: JSON array of {"brief": "..."}."""
        raw = _json.loads(tasks or "[]")
        if not isinstance(raw, list) or not raw:
            raise ValueError("tasks must be a non-empty JSON array of {brief, role?}")
        parsed = [
            SpawnTask(
                brief=str(t["brief"]),
                role=str(t.get("role", "scout")),
                budget_usd=float(t.get("budget_usd", 0.10)),
            )
            for t in raw
        ]
        results = scheduler.spawn_many(
            parsed,
            parent_id=parent_id,
            max_parallel=max_parallel,
            allow_writes=allow_writes,
        )
        return _json.dumps(
            [
                {"run_id": r.run_id, "ok": r.ok, "result": r.result, "error": r.error}
                for r in results
            ]
        )

    return [
        dspy.Tool(
            spawn_subagent,
            name="spawn_subagent",
            desc=(
                "Spawn one read-only child agent on an independent brief; "
                "verify its result before use"
            ),
        ),
        dspy.Tool(
            spawn_many,
            name="spawn_many",
            desc=(
                "Spawn 2-4 read-only child agents in parallel for INDEPENDENT "
                "parts only (JSON array); never for dependent steps or shared "
                "files; verify results before integrating"
            ),
        ),
    ]


# ── CLI Commands ──────────────────────────────────────────────────────────


@click.group(name="agent", cls=LLMGroup)
def agent_cmd():
    """Manage ReAct agents with MCP tools."""


@agent_cmd.command(name="new", cls=LLMCommand)
@click.argument("name")
@click.option(
    "--signature",
    "-s",
    default="question -> answer",
    help="Agent signature (default: 'question -> answer')",
)
@click.option(
    "--mcp-config",
    "-c",
    default=None,
    help="MCP config file path (default: Executor gateway if authorized, else .mcp.json)",
)
@click.option("--max-iters", default=10, type=int, help="Max agent iterations")
def agent_new(name: str, signature: str, mcp_config: str | None, max_iters: int):
    """Create a new ReAct agent with MCP tools.

    NAME: Agent name (e.g., git-analyzer)

    Scans MCP servers (git-mcp, mlflow, etc.) and saves the full tool
    inventory so `agent run` can select the right tools on-the-fly.
    """
    mcp_config = mcp_config or _default_mcp_config()
    click.echo(f"  Loading MCP tools from {mcp_config}...")
    _sessions, tools = load_mcp_tools_sync(mcp_config)

    if not tools:
        click.echo("  No MCP tools loaded. Agent will have no tools.")
    else:
        click.echo(f"  Indexed {len(tools)} MCP tools")

    # Save agent config
    _tools = tools or []
    agent_config = {
        "name": name,
        "signature": signature,
        "max_iters": max_iters,
        "mcp_config": mcp_config,
        "tool_count": len(_tools),
        "tool_names": [t.name for t in _tools],
    }

    agent_path = agents_dir() / f"{name}.json"
    write_json(agent_path, agent_config)
    click.echo(f"  Agent '{name}' saved to {agent_path}")

    if tools:
        assert tools is not None  # narrow for pyright
        click.echo(f"\n  Tools available ({len(tools)} total):")
        # Group by server prefix (first segment before underscore)
        for t in tools:
            desc_short = (t.desc or "")[:80].replace("\n", " ").strip()
            click.echo(f"    • {t.name}: {desc_short}...")
        click.echo("")
        click.echo("  Run `dspytools agent run <name> <question>` to use the agent.")
        click.echo(
            "  Only the top-k most relevant tools are loaded per-question (BM25)."
        )


@agent_cmd.command(name="list", cls=LLMCommand)
def agent_list():
    """List saved agents."""
    from dspytools.core.registry import list_agents

    agents = list_agents()
    if agents:
        for a in agents:
            click.echo(f"  {a['name']}  ({a['size']}B)")
    else:
        click.echo("  No agents configured")



def _memory_question(question: str) -> str:
    """Store the current user message, not the Discord instruction/history wrapper."""
    start = "[CURRENT MESSAGE FROM BEN]"
    end = "[END CURRENT MESSAGE]"
    if start not in question:
        return question
    chunk = question.split(start, 1)[1]
    if end in chunk:
        chunk = chunk.split(end, 1)[0]
    cleaned = chunk.strip()
    return cleaned or question


def _spawn_memory_backfill(memory_id: str) -> None:
    # Embed one saved memory in a detached process that outlives this CLI.
    # agent run is a short-lived subprocess, so a thread would die with it.
    # The child gets its own session and no inherited stdio, so a caller that
    # captures our stdout (the Discord bot) sees EOF as soon as we exit.
    import subprocess
    import sys

    from dspytools.config.settings import config_dir

    log_path = config_dir() / "memory" / "backfill.log"
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(log_path, "ab")  # noqa: SIM115 - closed in finally after Popen
    except OSError:
        log = subprocess.DEVNULL
    try:
        subprocess.Popen(
            [sys.executable, "-m", "dspytools.memory.backfill", memory_id],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
            close_fds=True,
        )
    finally:
        if log is not subprocess.DEVNULL:
            log.close()


def _echo_react_trajectory(result) -> None:
    """Print ReAct tool calls, inputs, and outputs after the answer block."""
    history = getattr(result, "history", None)
    messages = getattr(history, "messages", None) or []
    click.echo("  Trajectory:")
    if not messages:
        click.echo("    (no tool turns recorded)")
        return
    for i, event in enumerate(messages, start=1):
        if not isinstance(event, dict):
            click.echo(f"    turn {i}: {event}")
            continue
        thought = event.get("next_thought")
        if thought:
            click.echo(f"    turn {i} thought: {str(thought).replace(chr(10), ' ')[:500]}")
        calls = event.get("tool_calls")
        if calls is None:
            continue
        dumped = calls.model_dump() if hasattr(calls, "model_dump") else calls
        click.echo(f"    turn {i} tools: {dumped}")


@agent_cmd.command(name="run", cls=LLMCommand)
@click.argument("name")
@click.argument("question")
@click.option("--model", help="LM to use for the agent")
@click.option("--max-iters", default=10, type=int, help="Max agent iterations")
@click.option(
    "--top-k",
    default=5,
    type=int,
    help="Number of top-ranked tools to load per question (default: 5)",
)
@click.option(
    "--show-tools/--hide-tools",
    default=False,
    help="Show which tools were selected for this question",
)
@click.option(
    "--agent-type",
    type=click.Choice(["react", "react-v2"]),
    default="react",
    help=(
        "Agent loop; both values build dspy.ReAct (DSPy 3.5: ReAct IS the "
        "structured loop). 'react-v2' is kept as a legacy alias."
    ),
)
@click.option(
    "--parallel-tools",
    is_flag=True,
    default=False,
    help=(
        "Let one agent turn issue several tool calls (native function calling "
        "required); off by default"
    ),
)
@click.option(
    "--subagents/--no-subagents",
    default=False,
    help=(
        "Give the agent spawn_subagent/spawn_many tools so it can fan out "
        "independent work to bounded read-only children; off by default"
    ),
)
@click.option(
    "--child-tool",
    "child_tools",
    multiple=True,
    help=(
        "MCP tool name a child may use (repeatable). Default: none - children "
        "are pure reasoning unless named explicitly"
    ),
)
@click.option(
    "--child-budget",
    default=0.0,
    type=float,
    help=(
        "Total USD budget shared by all spawned children (0 = unbounded). "
        "Exhaustion stops further spawns"
    ),
)
@click.option(
    "--record-events/--no-record-events",
    default=True,
    help="Record child hook events as JSONL under the dspytools data dir",
)
@click.option(
    "--trajectory/--no-trajectory",
    default=False,
    help="Also record child hook events in the H3 trajectory store",
)
@click.option(
    "--otel-endpoint",
    default=None,
    help=(
        "OTLP/HTTP traces endpoint; exports child hook events as OTel spans "
        "(needs the otel extra)"
    ),
)
@click.option(
    "--allow-child-writes",
    is_flag=True,
    default=False,
    help=(
        "Owner approval for children to load mutating tools named with "
        "--child-tool (recorded on every child run)"
    ),
)
@click.option(
    "--async-memory-save",
    is_flag=True,
    default=False,
    help=(
        "Store the run memory immediately without embedding, then embed it in a "
        "detached background process so the command exits without waiting on the embedder"
    ),
)
def agent_run(
    name: str,
    question: str,
    model: str | None,
    max_iters: int,
    top_k: int,
    show_tools: bool,
    agent_type: str,
    parallel_tools: bool,
    subagents: bool,
    child_tools: tuple[str, ...],
    child_budget: float,
    record_events: bool,
    trajectory: bool,
    otel_endpoint: str | None,
    allow_child_writes: bool,
    async_memory_save: bool,
):
    """Run an agent with a question.

    Only the top-k most relevant tools (by BM25 score against the question)
    are loaded into the ReAct agent, keeping the prompt within the LM's
    context window.

    Examples:

    \b
        dspytools agent run my-agent "list git repositories"
        dspytools agent run my-agent "search mlflow traces" --top-k 3
        dspytools agent run my-agent "compare two programs" --show-tools
        dspytools agent run my-agent "summarize a repo" --agent-type react-v2
        dspytools agent run my-agent "audit 3 repos" --parallel-tools
    """
    setup_dspy(model=model)

    agent_path = agents_dir() / f"{name}.json"
    if not agent_path.exists():
        click.echo(f"  Agent '{name}' not found", err=True)
        raise click.Abort()

    config = read_json(agent_path)

    # Load full MCP tool pool
    click.echo(f"  Loading MCP tools from {config.get('mcp_config', '.mcp.json')}...")
    _sessions, tools = load_mcp_tools_sync(    config.get("mcp_config") or _default_mcp_config())

    if not tools:
        click.echo("  No MCP tools available. Running without tools.")
    else:
        click.echo(f"  Pool: {len(tools)} tools indexed")

    # Rank and select top-k tools for this question
    if tools:
        ranked = _rank_tools(question, tools, k=top_k)
        selected = [t for t, _ in ranked]
        click.echo(
            f"  Selected {len(selected)}/{len(tools)} tools "
            f"(BM25 rank, top-{top_k} for question)"
        )
        for t, score in ranked:
            desc_short = t.desc[:60].replace("\n", " ")
            if show_tools:
                click.echo(f"    {score:.3f}  {t.name}: {desc_short}...")
            else:
                click.echo(f"    • {t.name}")
        tools = selected
    else:
        selected = tools

    from dspytools.core._dspy import dspy

    max_iters = min(max_iters, config.get("max_iters", 10))
    # DSPy 3.5: dspy.ReAct IS the structured loop (typed `submit` tool, History,
    # termination_reason). dspy.ReActV2 is just a deprecated alias of it, so both
    # --agent-type values build the same module.
    if agent_type == "react-v2":
        click.echo("  Note: --agent-type react-v2 is an alias of react in DSPy 3.5")

    if subagents:
        mutating = _check_child_write_policy(
            child_tools, allow_child_writes=allow_child_writes
        )
        _check_child_tool_scope(child_tools)
        if mutating:
            click.echo(
                f"  WARNING: children may mutate via {list(mutating)} "
                "(owner-approved, recorded on each child run)"
            )
        registry = ChildRunRegistry()
        root = registry.create(
            parent_id=None,
            role=config.get("name", name),
            brief=question,
        )
        events_path = data_dir() / f"child_events_{root.id}.jsonl"
        hooks = [EventRecorder(events_path)] if record_events else []
        if trajectory:
            from dspytools.evolve.layers.trajectory import TrajectoryLayer

            hooks.append(
                CallbackHook(
                    lambda e: TrajectoryLayer.record(
                        run_id=e.run_id,
                        action_name=type(e).__name__,
                        inputs={"data": e.data},
                        outputs={},
                        metadata={
                            "parent_id": e.parent_id,
                            "depth": e.depth,
                            "iteration": e.iteration,
                        },
                    )
                )
            )
        if otel_endpoint:
            from dspytools.core.hooks import make_otel_exporter

            try:
                hooks.append(make_otel_exporter(otel_endpoint))
            except ImportError as err:
                raise click.ClickException(
                    "  --otel-endpoint needs the otel extra: uv sync --extra otel"
                ) from err
        budget_pool = BudgetPool(child_budget) if child_budget > 0 else None
        scheduler = ChildScheduler(
            _make_child_runner(
                mcp_config=    config.get("mcp_config") or _default_mcp_config(),
                allowed_tools=tuple(child_tools),
                max_iters=max_iters,
                hooks=tuple(hooks),
            ),
            registry,
            max_workers=2,
            hooks=hooks,
            budget_pool=budget_pool,
            on_child_finished=_child_mlflow_observer(),
        )
        selected = [
            *selected,
            *_make_spawn_tools(
                scheduler=scheduler,
                parent_id=root.id,
                allow_writes=allow_child_writes,
            ),
        ]
        budget_note = f"${child_budget:.2f}" if budget_pool else "unbounded"
        click.echo(
            f"  Subagent tools enabled - root run {root.id}; child tools: "
            f"{list(child_tools) or 'none (pure reasoning, read-only)'}; budget {budget_note}"
        )
        if record_events:
            click.echo(f"  Child events: {events_path}")

    # Recall past context before the ReAct loop. Memory is best-effort:
    # an empty or broken store must never crash agent run.
    from dspytools.memory.manager import retrieve_context
    from dspytools.prompts import PROMPT_ID, PROMPT_VERSION, PersonalAssistantSignature

    try:
        memory_ctx = retrieve_context(question, agent_id=None, limit=5)
    except Exception:  # noqa: BLE001 - recall is best-effort
        memory_ctx = ""

    click.echo(f"  Prompt: {PROMPT_ID} {PROMPT_VERSION}")
    try:
        import mlflow

        if mlflow.active_run() is not None:
            mlflow.set_tags({"prompt_id": PROMPT_ID, "prompt_version": PROMPT_VERSION})
    except Exception:  # noqa: BLE001, S110 - tagging is best-effort
        pass

    agent = dspy.ReAct(PersonalAssistantSignature, tools=selected, max_iters=max_iters)

    click.echo("  Running agent...")
    # A failed forced submit raises (AdapterParseError, ContextWindowExceededError)
    # rather than returning a partial Prediction — report it as a CLI error.
    from dspytools.commands.run import (
        _agent_errors,
        _agent_failure,
        _parallel_tools_context,
    )

    try:
        from dspytools.core.parse_retry import parse_retry_context

        with _parallel_tools_context(parallel_tools), parse_retry_context(name == "gw-agent"):
            result = agent(question=question, memory_context=memory_ctx)
    except _agent_errors() as err:
        if subagents:
            registry.update(root.id, status="failed", error=str(err)[:500])
        raise _agent_failure(err) from err
    answer = getattr(result, "answer", None)
    termination = getattr(result, "termination_reason", "unknown")
    turns = len(getattr(getattr(result, "history", None), "messages", None) or [])
    if subagents:
        registry.update(
            root.id,
            status="completed",
            result=(str(answer) if answer else f"terminated without answer: {termination}")[:500],
        )
    if answer is None or answer == "":
        click.echo(f"\n  Agent terminated without an answer: {termination}")
    else:
        click.echo(f"\n  Answer: {answer}")
    click.echo(f"  Termination: {termination}   Turns: {turns}")
    if trajectory or show_tools:
        _echo_react_trajectory(result)
    # Best-effort memory capture: persist the run so future agent runs can recall it.
    import os

    from dspytools.memory.manager import get_memory_manager

    try:
        captured = get_memory_manager().add(
            content=f"agent run [{name}] Q: {_memory_question(question)} -> {answer or '(no answer)'} (termination={termination}, turns={turns})",
            user_id=os.environ.get("DSPYTOOLS_MEMORY_USER", "ben"),
            agent_id=name,
            metadata={"kind": "agent-run", "agent": name, "termination": termination},
            **({"embed": False} if async_memory_save else {}),
        )
        if async_memory_save and captured.get("id") and captured.get("embedded") is False:
            _spawn_memory_backfill(str(captured["id"]))
    except Exception as err:  # noqa: BLE001 - memory capture is best-effort
        click.echo(f"  Memory capture failed: {err}", err=True)
    else:
        if captured.get("embedded") is False and not async_memory_save:
            click.echo(
                "  Memory captured without embedding (embedder unavailable) - "
                "graph search still finds it and it re-embeds on the next add",
                err=True,
            )


@agent_cmd.command(name="delete", cls=LLMCommand)
@click.argument("name")
@click.confirmation_option(prompt="Delete this agent?")
def agent_delete(name: str):
    """Delete a saved agent."""
    from dspytools.core.registry import delete_agent

    if delete_agent(name):
        click.echo(f"  Deleted agent '{name}'")
    else:
        click.echo(f"  Agent '{name}' not found", err=True)
        raise click.Abort()


@agent_cmd.command(name="spawn")
@click.argument("brief")
@click.option(
    "--mcp-config",
    "-c",
    default=None,
    help="MCP config file path (default: Executor gateway if authorized, else .mcp.json)",
)
@click.option(
    "--child-tool",
    "child_tools",
    multiple=True,
    help="MCP tool a child may use (repeatable). Default: none (pure reasoning)",
)
@click.option("--role", default="scout", help="Role recorded on the child run")
@click.option("--budget", "budget_usd", default=0.10, type=float, help="Recorded budget in USD")
@click.option("--max-iters", default=8, type=int, help="Max child iterations")
@click.option("--model", help="LM to use for the child")
@click.option(
    "--allow-child-writes",
    is_flag=True,
    default=False,
    help="Owner approval for the child to load mutating tools named with --child-tool",
)
def agent_spawn(
    brief: str,
    mcp_config: str | None,
    child_tools: tuple[str, ...],
    role: str,
    budget_usd: float,
    max_iters: int,
    model: str | None,
    allow_child_writes: bool,
):
    """Run one read-only child agent directly (no parent).

    The child loads only the MCP tools named with --child-tool (none by
    default), so it cannot mutate anything unless you name a mutating tool.
    The run is recorded in the child-run registry (see `agent tree`).
    """
    mcp_config = mcp_config or _default_mcp_config()
    setup_dspy(model=model)
    _check_child_write_policy(child_tools, allow_child_writes=allow_child_writes)
    _check_child_tool_scope(child_tools)
    scheduler = ChildScheduler(
        _make_child_runner(
            mcp_config=mcp_config,
            allowed_tools=child_tools,
            max_iters=max_iters,
        ),
        ChildRunRegistry(),
        max_workers=1,
        on_child_finished=_child_mlflow_observer(),
    )
    res = scheduler.spawn_many(
        [
            SpawnTask(
                brief=brief,
                role=role,
                tools=child_tools,
                budget_usd=budget_usd,
                max_iters=max_iters,
            )
        ],
        allow_writes=allow_child_writes,
    )[0]
    if res.ok:
        click.echo(f"\n  Child {res.run_id} ({res.duration_s:.1f}s, ${res.spent_usd:.4f})")
        click.echo(f"  {res.result}")
    else:
        click.echo(f"\n  Child {res.run_id} failed: {res.error}", err=True)
        raise click.Abort()


@agent_cmd.command(name="tree")
@click.argument("run_id", required=False)
def agent_tree(run_id: str | None):
    """Show spawned child runs - the tree under RUN_ID, or every recorded run."""
    registry = ChildRunRegistry()
    if run_id:
        try:
            root = registry.get(run_id)
        except KeyError as err:
            raise click.ClickException(f"unknown child run: {run_id}") from err
        rows = [root, *registry.tree(run_id)]
    else:
        rows = sorted(registry.all(), key=lambda r: r.created_at)
    if not rows:
        click.echo("  No child runs recorded")
        return
    for r in rows:
        indent = "  " * (r.depth + 1)
        spent = f"${r.spent_usd:.2f}/${r.budget_usd:.2f}"
        click.echo(
            f"{indent}{r.id}  {r.role:<14} {r.status:<10} {spent:<14} {r.brief[:60]}"
        )


@agent_cmd.command(name="trace")
@click.argument("run_id")
@click.option("--jsonl", "as_json", is_flag=True, default=False, help="Print raw JSONL records")
def agent_trace(run_id: str, as_json: bool):
    """Print the recorded hook events for a root run (see `agent run --subagents`)."""
    path = data_dir() / f"child_events_{run_id}.jsonl"
    if not path.exists():
        click.echo(f"  No event file for {run_id}: {path}", err=True)
        candidates = sorted(data_dir().glob("child_events_*.jsonl"))
        if candidates:
            click.echo("  Recorded runs:", err=True)
            for c in candidates[-10:]:
                click.echo(f"    {c.stem.removeprefix('child_events_')}", err=True)
        raise click.Abort()
    events = read_events(path)
    if as_json:
        import json as _json

        for e in events:
            click.echo(_json.dumps(e, default=str))
        return
    for e in events:
        indent = "  " * (int(e.get("depth") or 0) + 1)
        it = f" it={e['iteration']}" if e.get("iteration") else ""
        brief = (e.get("data") or {}).get("brief", "")
        brief = f"  {brief[:50]}" if brief else ""
        click.echo(
            f"{indent}{e.get('event', '?'):<20} {e.get('run_id', '?'):<16}{it}{brief}"
        )


@agent_cmd.command(name="login")
@click.argument("gateway", type=click.Choice(["executor"]))
@click.option(
    "--url", default="https://mcp.executor.sh/mcp", help="Gateway MCP endpoint"
)
def agent_login(gateway: str, url: str):
    """Authorize the agent with a tool gateway (OAuth device flow).

    Stores the bearer token at ~/.config/dspytools/executor_token.json (0600).
    Then point an MCP server entry at the gateway:

    \b
        {"url": "https://mcp.executor.sh/mcp",
         "headers": {"Authorization": "Bearer ${EXECUTOR_TOKEN}"}}

    The tools the agent gets are exactly what the owner grants on the
    gateway side - nothing more.
    """
    from dspytools.mcp.auth import login, token_path

    token = login(url)
    click.echo(f"  Authorized - token stored at {token_path()}")
    click.echo(f"  Scope: {token.scope}")
