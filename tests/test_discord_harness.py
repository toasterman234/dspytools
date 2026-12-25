"""Offline regression and side-effect safety scenarios for the gateway."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from dspytools.commands.agent import _rank_tools
from dspytools.core._dspy import dspy
from dspytools.core.parse_retry import ParseRetryAdapter, parse_retry_context
from dspytools.prompts import PROMPT_TEXT, PROMPT_VERSION, load_discord_adapter


def test_meta_tools_and_iteration_budget():
    path = Path(__file__).parents[1] / "scripts" / "discord_bot.py"
    tree = ast.parse(path.read_text())
    run = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_agent"
    )
    args = next(
        n.args[0]
        for n in ast.walk(run)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "run"
    )
    flags = [n.value for n in args.elts if isinstance(n, ast.Constant)]
    assert flags[flags.index("--max-iters") + 1] == "10"
    assert flags[flags.index("--top-k") + 1] == "6"
    pool = [
        SimpleNamespace(name=n, desc=n)
        for n in ("skills", "search", "describe", "call", "execute", "resume")
    ]
    for question in ("board", "joke", "wake up", "missing capability", ""):
        assert {t.name for t, _ in _rank_tools(question, pool, k=6)} == {
            t.name for t in pool
        }


def test_prompt_contract():
    assert PROMPT_VERSION == "v1.0.1"
    for text in (
        'tools["dspy-agent-board"]',
        "board_find_dedup",
        "board_show",
        "never promise",
        "keep it professional",
        "CURRENT MESSAGE FROM BEN",
    ):
        assert text.lower() in PROMPT_TEXT.lower()
    adapter = load_discord_adapter()
    assert "optional" in adapter
    assert "End with one line:" not in adapter


def parse_error():
    return dspy.AdapterParseError("stub", dspy.Signature("question -> answer"), "")


def test_retry_once_with_cache_bypass_and_no_mutation():
    adapter = Mock(side_effect=[parse_error(), [{"answer": "ok"}]])
    wrapped = ParseRetryAdapter(adapter)
    options = {"temperature": 0}
    assert wrapped(None, options, None, [], {"question": "q"}) == [{"answer": "ok"}]
    assert adapter.call_count == 2
    assert adapter.call_args_list[1].args[1]["cache"] is False
    assert options == {"temperature": 0}


def test_permanent_parse_failure_stops_after_two_attempts():
    adapter = Mock(side_effect=parse_error())
    with pytest.raises(dspy.AdapterParseError):
        ParseRetryAdapter(adapter)(None, {}, None, [], {})
    assert adapter.call_count == 2


def test_non_parse_failure_not_retried():
    adapter = Mock(side_effect=ValueError("bad configuration"))
    with pytest.raises(ValueError):
        ParseRetryAdapter(adapter)(None, {}, None, [], {})
    assert adapter.call_count == 1


def test_context_restores_original_adapter_even_on_failure():
    original = dspy.settings.adapter
    with pytest.raises(RuntimeError), parse_retry_context():
        assert isinstance(dspy.settings.adapter, ParseRetryAdapter)
        raise RuntimeError("stop")
    assert dspy.settings.adapter is original


def test_multi_step_write_then_parse_error_does_not_repeat_write():
    """Actual ReAct loop: one successful write, malformed next turn, submit."""
    writes = []

    def board_add(title: str) -> str:
        """Add a task to the isolated test board."""
        writes.append(title)
        return "task_isolated"

    lm = dspy.utils.DummyLM(
        [
            {
                "next_thought": "record gap",
                "tool_calls": {
                    "tool_calls": [{"name": "board_add", "args": {"title": "gap"}}]
                },
            },
            {
                "next_thought": "report receipt",
                "tool_calls": {
                    "tool_calls": [
                        {"name": "submit", "args": {"answer": "task_isolated"}}
                    ]
                },
            },
        ]
    )
    base = dspy.ChatAdapter(use_native_function_calling=False)
    calls = 0

    class InjectOneFailure:
        def __getattr__(self, name):
            return getattr(base, name)

        def __call__(self, *args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise parse_error()
            return base(*args, **kwargs)

    with dspy.context(lm=lm, adapter=ParseRetryAdapter(InjectOneFailure())):
        result = dspy.ReAct("question -> answer", tools=[board_add], max_iters=10)(
            question="log gap"
        )
    assert writes == ["gap"]
    assert result.answer == "task_isolated"
    assert result.termination_reason == "submit"
    assert calls == 3


def test_real_empty_engine_completion_retried_before_forced_submit(monkeypatch):
    """Exercise installed BAML parsing and the real LM response-cache boundary."""
    import json

    from dspy.adapters.baml_adapter import BAMLAdapter

    # A fake engine must never share the real user's persistent response cache,
    # or a previous run's scripted empty response can become its starting state.
    monkeypatch.setattr(dspy.cache, "enable_disk_cache", False)
    dspy.cache.reset_memory_cache()

    class Engine:
        def __init__(self):
            self.calls = 0

        def complete(self, request):
            self.calls += 1
            body = (
                ""
                if self.calls == 1
                else json.dumps(
                    {
                        "next_thought": "done",
                        "tool_calls": {
                            "tool_calls": [
                                {"name": "submit", "args": {"answer": "recovered"}}
                            ]
                        },
                    }
                )
            )
            return dspy.lm15.Response(
                id=None,
                model=request.model,
                message=dspy.lm15.Message.assistant([dspy.lm15.TextPart(body)]),
                finish_reason="stop",
                usage=dspy.lm15.Usage(input_tokens=0, output_tokens=0, total_tokens=0),
            )

    engine = Engine()
    lm = dspy.LM("openai/empty-response-test", engine=engine, cache=True)
    with (
        dspy.context(lm=lm, adapter=BAMLAdapter(use_native_function_calling=False)),
        parse_retry_context(),
    ):
        result = dspy.ReAct("question -> answer", tools=[], max_iters=10)(
            question="unique empty completion regression"
        )
    assert engine.calls == 2
    assert result.answer == "recovered"
    assert result.termination_reason == "submit"
