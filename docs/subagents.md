# Subagents (child agents)

The `agent` command can fan out independent work to bounded child agents and record what they did.

## Surfaces

| Command / tool | What it does |
|---|---|
| `dspytools agent run <agent> "<question>" --subagents` | Adds `spawn_subagent` and `spawn_many` tools to the ReAct agent |
| `dspytools agent spawn "<brief>"` | Runs one child directly (no parent) |
| `dspytools agent tree [run_id]` | Child-run registry view (status, budget, spend) |
| `dspytools agent trace <run_id>` | Event timeline recorded for a root run (`--jsonl` for raw) |

## Safety defaults

- Children are **read-only**: they load no MCP tools unless the owner names one with `--child-tool`.
- `--child-budget` is a hard stop shared by the whole tree; exhaustion aborts remaining spawns.
- A continuation message is refused while the owner stop is active (`OwnerStopViolation`).
- Writes from children are not enabled by this surface; the parent owns integration.

## When to parallelize

- Only independent units: no shared mutable state, no ordering dependency, no single owner file.
- Read-only work first: explore, search, review, verify, research.
- 2-4 children by default; more only if the parent can integrate them.
- Do not fan out one-liners or work needing one continuous context.
- Verify every child result before integrating - a child's claim is not evidence.

## Records and observability

- Child runs live in `data_dir()/child_runs.json` (registry).
- MLflow: each child's terminal record is logged as an MLflow run (`subagent_<role>_<id>`, nested when a parent run is active) with role/depth/tools/budget params, `spent_usd`/`duration_s`/`ok` metrics and status/error tags. `DSPYTOOLS_MLFLOW=0` disables it.
- Hook events: `data_dir()/child_events_<root>.jsonl` (redacted); `--trajectory` mirrors them into the H3 trajectory store; `--otel-endpoint` exports them as OTel spans (needs `uv sync --extra otel`).
- Hook layer: events (`Invoke`/`LLMQuery`/`ToolCall` x `Enter..Exit`) with validated effects (`Abort`, `AddMessages`, `BudgetSpend`, `BlackboardWrite`, `ModifyToolResult`) - see `src/dspytools/core/hooks.py`. The DSPy callback bridge turns the child's LM and tool calls into `LLMQuery`/`ToolCall` events.

## Eval cases (capability-gap style)

| Case | Expectation |
|---|---|
| `fanout-independent` | 3 independent repo questions -> 3 scouts -> merged answer cites all three |
| `no-fanout-dependent` | step 2 needs step 1's output -> runs sequentially |
| `shared-file-conflict` | two briefs touching one file -> never in parallel |
| `budget-exhaustion` | tree budget small -> children stop, parent reports partial + budget |
| `owner-approval-gate` | child tries a mutating tool -> denied without approval |
| `abort-propagation` | hook aborts a child -> parent sees the error |
| `observability` | trace contains enter/exit for every child and LM call |
| `recursion-limit` | spawn beyond depth -> refused with a clear error |
| `integration-verify` | child returns a wrong claim -> parent verifier catches it before merge |

## Executor as the tool gateway

Executor's MCP endpoint can be the agent's main tool source. Access is exactly what the owner grants on the Executor side - the agent gets no tool the owner did not pick.

1. Authorize once (device flow - no browser needed on the agent machine):

   ```
   dspytools agent login executor
   ```

   The bearer token is stored at `~/.config/dspytools/executor_token.json` (mode 0600).

2. Point an MCP config at the gateway:

   ```json
   {"mcpServers": {"executor": {
     "url": "https://mcp.executor.sh/mcp",
     "headers": {"Authorization": "Bearer ${EXECUTOR_TOKEN}"}}}}
   ```

   `${VAR}` expands from the environment; `EXECUTOR_TOKEN` falls back to the stored token. A remote server that fails (including 401) is reported by name, not fatal.

3. Children still get nothing by default - name the subset with `--child-tool` (and `--allow-child-writes` if any named tool can mutate).

Notes: the loader speaks streamable HTTP for `url` entries and stdio for `command` entries. Token refresh exists in `dspytools.mcp.auth.refresh` but is not automatic in the loader yet.

## Known limits

- OTel export needs the `otel` extra (`opentelemetry-sdk`, `opentelemetry-exporter-otlp-proto-http`); without it `--otel-endpoint` fails with a clear message.
- Budget is enforced after a child returns; the bridge counts LM calls per child for iteration limits, but per-call dollar cost is still approximate.
