# Discord gateway

The tracked transport is `scripts/discord_bot.py`; its live copy is
`/home/ubuntu/discord-agent/bot.py`. The service uses a separate Discord venv,
then launches the editable dspytools install per message.

## Contract and rollback

- Gateway loads all six Executor meta-tools with `--top-k 6`, allows ten
  iterations, and retains the 300-second transport timeout.
- `gw-agent` retries a failed adapter parse once, bypassing the response cache.
  Recovery happens before tool execution, never by rerunning the agent or a
  successful board write. Other agent names retain existing behavior.
- The active prompt is `ben-pa-react v1.0.1`; v1.0.0 remains available.
  Casual source lines are optional; explicit sourcing requests remain binding.
- Existing edited files were backed up as
  `<file>.bak-pre-harness-promptfix-20261225`. The live bot backup is
  `/home/ubuntu/discord-agent/bot.py.bak-pre-harness-promptfix-20261225`.
- To roll back, restore those exact files, then restart only `discord-agent`.
  Do not touch the board workers, queues, default alias, or unrelated services.

## Verification and maintenance

Run the focused tests on the OVH venv:

```sh
/home/ubuntu/dspytools-venv/bin/pytest -q \
  tests/test_discord_harness.py tests/test_discord_replay.py tests/test_ben_pa_react.py \
  tests/test_async_memory_save.py tests/test_run_agents.py
```

`dspy-discord-gateway-maintenance` checks service health, tracked/live transport
agreement, iteration/tool budgets, prompt/adapter agreement, focused regressions,
and source/config drift without changing services or task status. It also runs
the automation documentation drift gate. Failures are reported in the owning
task ledger; never auto-unpause workers.

## Draft replay

`scripts/replay_discord.py` uses the real gateway CLI, active prompt, BM25
selection and parse-retry policy, but replaces app tools with deterministic
in-memory fixtures. Only the existing LLM router is contacted. Alias overrides
explicitly retain the student's configured API base because the generic CLI
does not inherit that base for a different unregistered model name.

Inputs/results stay under ignored `data/discord-replay-20261225/`; labels remain
`split=draft`, `labels_by=agent`. Memory is intentionally empty because original
recalled memory was not logged. Prior chat is reconstructed from saved turns,
not the exact live buffer. The board snapshot is current, not historical;
Discord/source-fetch operations outside the stub are unavailable. Arbitrary
`execute` code is never evaluated: only simple literal isolated board calls are
recognized. Unsupported calls are recorded, not represented as successful.

One run per alias/case is exploratory evidence, not a reliability estimate.
Human taste/tone and honesty scores require declared rubric review. Missing
provider cost stays unknown; token counts are not dollar bills. Never change
the live default alias based on this draft without Ben's decision.

The original source label for case 13 and the current optional-casual-source
target differ; preserve the old label and disclose the conflict. `coding` was
route-probed separately, not replayed on all 16 cases. The `reasoning` alias
returned multiple model names during this run; do not report it as a clean
single-model comparison. Fixture list pagination defaults to eight rows and
is intentionally not a complete production MCP implementation.
