"""Hook layer contracts (M2): events, effects, budgets, limits, owner stop, recording."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from dspytools.core.hooks import (
    Abort,
    AbortedError,
    AddMessages,
    Blackboard,
    BlackboardWrite,
    BudgetExceededError,
    BudgetHook,
    BudgetPool,
    CallbackHook,
    DSPyCallbackBridge,
    EventRecorder,
    Hook,
    HookScope,
    InvalidEffectError,
    InvokeEnter,
    InvokeExit,
    IterationLimit,
    LLMQueryComplete,
    LLMQueryEnter,
    ModifyToolResult,
    OTelExporter,
    OwnerStopViolation,
    RecursionLimit,
    ToolCallComplete,
    ToolCallEnter,
    active_hooks,
    dispatch,
    read_events,
    translate_dspy_callback,
)


class Recorder(Hook):
    def __init__(self):
        self.events: list[str] = []

    def on_any(self, e):
        self.events.append(type(e).__name__)
        return []


class TestDispatch(unittest.TestCase):
    def test_event_order_around_invoke(self):
        rec = Recorder()
        for ev in (
            InvokeEnter("r"),
            LLMQueryEnter("r", iteration=0),
            LLMQueryComplete("r", iteration=0),
            ToolCallEnter("r"),
            ToolCallComplete("r"),
            InvokeExit("r"),
        ):
            dispatch(ev, [rec])
        self.assertEqual(
            rec.events,
            [
                "InvokeEnter",
                "LLMQueryEnter",
                "LLMQueryComplete",
                "ToolCallEnter",
                "ToolCallComplete",
                "InvokeExit",
            ],
        )

    def test_abort_effect_returned(self):
        class A(Hook):
            def on_llm_query_enter(self, e):
                return [Abort("stop now")]

        effects = dispatch(LLMQueryEnter("r"), [A()])
        self.assertIsInstance(effects[0], Abort)
        self.assertEqual(effects[0].error, "stop now")

    def test_invalid_effect_raises(self):
        class B(Hook):
            def on_llm_query_enter(self, e):
                return [ModifyToolResult("nope")]

        with self.assertRaises(InvalidEffectError):
            dispatch(LLMQueryEnter("r"), [B()])

    def test_blackboard_write_boundary(self):
        board = Blackboard()
        seen: list[dict] = []

        class Reader(Hook):
            def on_invoke_enter(self, e):
                seen.append(board.snapshot())
                return []

        class Writer(Hook):
            def on_invoke_enter(self, e):
                return [BlackboardWrite("phase", "scout")]

        dispatch(InvokeEnter("r"), [Reader(), Writer()], board)
        # the write is applied at the boundary: the same event does not see it
        self.assertNotIn("phase", seen[0])
        self.assertEqual(board.snapshot()["phase"], "scout")

    def test_owner_stop_refuses_continuation(self):
        board = Blackboard()
        board.owner_stop.active = True
        board.owner_stop.reason = "owner said stop"

        class Nudge(Hook):
            def on_llm_query_enter(self, e):
                return [AddMessages(("keep going",))]

        with self.assertRaises(OwnerStopViolation):
            dispatch(LLMQueryEnter("r"), [Nudge()], board)
        self.assertTrue(board.owner_stop.active)

    def test_continuation_allowed_without_owner_stop(self):
        class Nudge(Hook):
            def on_llm_query_enter(self, e):
                return [AddMessages(("keep going",))]

        effects = dispatch(LLMQueryEnter("r"), [Nudge()], Blackboard())
        self.assertIsInstance(effects[0], AddMessages)


class TestLimits(unittest.TestCase):
    def test_iteration_limit(self):
        hook = IterationLimit(2)
        self.assertEqual(dispatch(LLMQueryEnter("r", iteration=1), [hook]), [])
        self.assertIsInstance(dispatch(LLMQueryEnter("r", iteration=2), [hook])[0], Abort)

    def test_recursion_limit(self):
        hook = RecursionLimit(1)
        self.assertEqual(dispatch(InvokeEnter("r", depth=1), [hook]), [])
        self.assertIsInstance(dispatch(InvokeEnter("r", depth=2), [hook])[0], Abort)

    def test_budget_pool_hard_stop(self):
        pool = BudgetPool(0.25)
        pool.spend(0.2)
        with self.assertRaises(BudgetExceededError):
            pool.spend(0.1)
        self.assertEqual(pool.remaining(), 0.0)

    def test_budget_hook_spends_event_cost(self):
        pool = BudgetPool(0.02)
        hook = BudgetHook(pool)
        dispatch(LLMQueryComplete("r", data={"cost": 0.015}), [hook])
        self.assertAlmostEqual(pool.spent, 0.015)
        with self.assertRaises(BudgetExceededError):
            dispatch(LLMQueryComplete("r", data={"cost": 0.01}), [hook])


class TestScopesAndRecording(unittest.TestCase):
    def test_hook_scope_nesting(self):
        a, b = Recorder(), Recorder()
        with HookScope(a):
            self.assertEqual(active_hooks(), (a,))
            with HookScope(b):
                self.assertEqual(active_hooks(), (a, b))
            self.assertEqual(active_hooks(), (a,))
        self.assertEqual(active_hooks(), ())

    def test_event_recorder_jsonl_and_redaction(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "events.jsonl"
            recorder = EventRecorder(path)
            dispatch(
                InvokeEnter("r", data={"api_key": "sk-secret", "role": "scout"}),
                [recorder],
            )
            dispatch(LLMQueryEnter("r", iteration=1), [recorder])
            lines = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(len(lines), 2)
            self.assertEqual(lines[0]["event"], "InvokeEnter")
            self.assertEqual(lines[0]["data"]["api_key"], "[redacted]")
            self.assertEqual(lines[0]["data"]["role"], "scout")
            self.assertEqual(lines[1]["event"], "LLMQueryEnter")
            self.assertEqual(lines[1]["iteration"], 1)

    def test_callback_hook_forwards_all_events(self):
        seen = []
        hook = CallbackHook(seen.append)
        for ev in (InvokeEnter("r"), LLMQueryEnter("r", iteration=1), InvokeExit("r")):
            dispatch(ev, [hook])
        self.assertEqual(
            [type(e).__name__ for e in seen],
            ["InvokeEnter", "LLMQueryEnter", "InvokeExit"],
        )

    def test_read_events_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ev.jsonl"
            rec = EventRecorder(path)
            dispatch(InvokeEnter("r"), [rec])
            dispatch(InvokeExit("r"), [rec])
            events = read_events(path)
            self.assertEqual(
                [e["event"] for e in events], ["InvokeEnter", "InvokeExit"]
            )


class FakeSpan:
    def __init__(self, name):
        self.name = name
        self.attrs: dict = {}
        self.ended = False

    def set_attribute(self, key, value):
        self.attrs[key] = value

    def end(self):
        self.ended = True


class FakeTracer:
    def __init__(self):
        self.spans: list[FakeSpan] = []

    def start_span(self, name):
        span = FakeSpan(name)
        self.spans.append(span)
        return span


class TestDSPyBridge(unittest.TestCase):
    def test_lm_events_and_iteration_counter(self):
        rec = Recorder()
        bridge = DSPyCallbackBridge(run_id="r1", hooks=[rec])
        bridge.handle("lm", "start", "c1")
        bridge.handle("lm", "end", "c1")
        bridge.handle("lm", "start", "c2")
        self.assertEqual(
            rec.events, ["LLMQueryEnter", "LLMQueryComplete", "LLMQueryEnter"]
        )
        self.assertEqual(bridge.iteration, 2)

    def test_tool_events_carry_tool_name(self):
        seen: list = []

        class T(Hook):
            def on_tool_call_enter(self, e):
                seen.append(e.data.get("tool"))
                return []

        class Instance:
            name = "read"

        bridge = DSPyCallbackBridge(run_id="r", hooks=[T()])
        bridge.handle("tool", "start", "c3", Instance())
        self.assertEqual(seen, ["read"])

    def test_iteration_limit_aborts_via_bridge(self):
        bridge = DSPyCallbackBridge(run_id="r", hooks=[IterationLimit(1)])
        bridge.handle("lm", "start", "c1")
        with self.assertRaises(AbortedError):
            bridge.handle("lm", "start", "c2")

    def test_module_events_are_not_mapped(self):
        self.assertIsNone(translate_dspy_callback("module", "start", "x", run_id="r"))

    def test_bridge_attaches_cost_to_lm_end(self):
        seen: list = []

        class C(Hook):
            def on_llm_query_complete(self, e):
                seen.append(e.data.get("cost"))
                return []

        bridge = DSPyCallbackBridge(run_id="r", hooks=[C()], cost_reader=lambda: 0.02)
        bridge.handle("lm", "end", "c1")
        self.assertEqual(seen, [0.02])

    def test_bridge_without_cost_reader_has_no_cost(self):
        seen: list = []

        class C(Hook):
            def on_llm_query_complete(self, e):
                seen.append(e.data.get("cost"))
                return []

        bridge = DSPyCallbackBridge(run_id="r", hooks=[C()])
        bridge.handle("lm", "end", "c1")
        self.assertEqual(seen, [None])


class TestOTelExporter(unittest.TestCase):
    def test_span_pairing_and_redacted_attributes(self):
        tracer = FakeTracer()
        exporter = OTelExporter(tracer)
        dispatch(InvokeEnter("r1", data={"brief": "b", "api_key": "sk-secret"}), [exporter])
        dispatch(InvokeExit("r1"), [exporter])
        self.assertEqual(len(tracer.spans), 1)  # Enter started it, Exit ended it
        span = tracer.spans[0]
        self.assertTrue(span.ended)
        self.assertEqual(span.attrs["dspytools.event"], "InvokeExit")
        self.assertEqual(span.attrs["dspytools.data.api_key"], "[redacted]")
        self.assertEqual(span.attrs["dspytools.data.brief"], "b")

    def test_unpaired_event_becomes_instant_span(self):
        tracer = FakeTracer()
        exporter = OTelExporter(tracer)
        dispatch(LLMQueryComplete("r"), [exporter])
        self.assertEqual(len(tracer.spans), 1)
        self.assertTrue(tracer.spans[0].ended)


def _otel_sdk_installed() -> bool:
    if importlib.util.find_spec("opentelemetry") is None:
        return False
    return importlib.util.find_spec("opentelemetry.sdk.trace") is not None


@unittest.skipUnless(
    _otel_sdk_installed(), "otel extra not installed (uv sync --extra otel)"
)
class TestOTelExporterRealTracer(unittest.TestCase):
    """Verify OTelExporter against the real OpenTelemetry SDK, not a fake."""

    def test_real_tracer_records_paired_spans(self):
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
            InMemorySpanExporter,
        )

        memory = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(memory))
        try:
            exporter = OTelExporter(provider.get_tracer("dspytools-test"))
            dispatch(InvokeEnter("r1", data={"brief": "b"}), [exporter])
            dispatch(LLMQueryEnter("r1"), [exporter])
            dispatch(LLMQueryComplete("r1"), [exporter])
            dispatch(InvokeExit("r1"), [exporter])
        finally:
            provider.shutdown()

        spans = memory.get_finished_spans()
        self.assertEqual(len(spans), 2)
        by_name = {span.name: span for span in spans}
        self.assertIn("invoke:r1", by_name)
        self.assertIn("llm_query:r1", by_name)
        invoke = by_name["invoke:r1"]
        self.assertEqual(invoke.attributes["dspytools.run_id"], "r1")
        # The Exit event's attributes land on the span opened by Enter.
        self.assertEqual(invoke.attributes["dspytools.event"], "InvokeExit")


if __name__ == "__main__":
    unittest.main()
