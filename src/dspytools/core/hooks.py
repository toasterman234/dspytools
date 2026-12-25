"""Event/effect hook layer for subagent orchestration (M2).

JAZ-style split: hooks *observe* events and may only *influence* a run by
returning effects, and an effect returned at an event that does not accept
it raises (no silent no-op). Events fire around three spans - an agent
invoke, each LLM query and each tool call - at the stages
``Enter -> Send -> Complete -> Exit``.

M2 ships the mechanism, not a DSPy adapter: the scheduler in
``core/subagents.py`` dispatches invoke events and enforces budgets, and
``EventRecorder`` persists every event as JSONL. Threads do not inherit
context variables, so callers pass hooks explicitly; ``HookScope`` is for
same-thread nesting.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, ClassVar, Self

from dspytools.core.logging_config import get_logger

_log = get_logger(__name__)


# ── Events ────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Event:
    """Base event: who, where in the tree, and the payload."""

    run_id: str
    parent_id: str | None = None
    depth: int = 0
    iteration: int = 0
    data: dict[str, Any] = field(default_factory=dict)


class InvokeEnter(Event):
    """A child agent run is about to start."""


class InvokeExit(Event):
    """A child agent run ended (any outcome)."""


class LLMQueryEnter(Event):
    """An LLM call is about to be made (proposal stage)."""


class LLMQueryComplete(Event):
    """An LLM call returned (raw result stage)."""


class ToolCallEnter(Event):
    """A tool call is about to execute."""


class ToolCallComplete(Event):
    """A tool call returned."""


# ── Effects ───────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Effect:
    """Base effect - a hook's only way to influence a run."""


@dataclass(frozen=True)
class Abort(Effect):
    error: str = "aborted by hook"


@dataclass(frozen=True)
class AddMessages(Effect):
    messages: tuple[str, ...]


@dataclass(frozen=True)
class BudgetSpend(Effect):
    usd: float


@dataclass(frozen=True)
class BlackboardWrite(Effect):
    key: str
    value: Any


@dataclass(frozen=True)
class ModifyToolResult(Effect):
    value: Any


#: Which effect each event accepts. Anything else raises InvalidEffectError.
ACCEPTS: dict[type[Event], set[type[Effect]]] = {
    InvokeEnter: {Abort, AddMessages, BlackboardWrite},
    InvokeExit: {BlackboardWrite},
    LLMQueryEnter: {Abort, AddMessages, BlackboardWrite},
    LLMQueryComplete: {Abort, BlackboardWrite},
    ToolCallEnter: {Abort, ModifyToolResult, BlackboardWrite},
    ToolCallComplete: {Abort, BlackboardWrite},
}

_HANDLERS: dict[type[Event], str] = {
    InvokeEnter: "on_invoke_enter",
    InvokeExit: "on_invoke_exit",
    LLMQueryEnter: "on_llm_query_enter",
    LLMQueryComplete: "on_llm_query_complete",
    ToolCallEnter: "on_tool_call_enter",
    ToolCallComplete: "on_tool_call_complete",
}


# ── Errors ────────────────────────────────────────────────────────────────
class HookError(Exception):
    """Base error for the hook layer."""


class InvalidEffectError(HookError):
    """A hook returned an effect at an event that does not accept it."""


class AbortedError(HookError):
    """A hook aborted the run."""


class BudgetExceededError(HookError):
    """The shared budget pool is exhausted."""


class IterationLimitError(HookError):
    """The per-level iteration cap was reached."""


class RecursionLimitError(HookError):
    """The invoke nesting cap was reached."""


class OwnerStopViolation(HookError):
    """A hook tried to inject a continuation while an owner stop is active."""


# ── Blackboard + owner stop ──────────────────────────────────────────────
@dataclass
class OwnerStop:
    """The owner's explicit stop - never cleared by an agent or hook."""

    active: bool = False
    reason: str = ""


class Blackboard:
    """Shared scratch space for hooks of one invoke tree (thread-safe)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._values: dict[str, Any] = {}
        self.owner_stop = OwnerStop()

    def write(self, key: str, value: Any) -> None:
        with self._lock:
            self._values[key] = value

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._values)


# ── Hooks ────────────────────────────────────────────────────────────────
class Hook:
    """Subclass and override the typed handler for the event you care about."""

    def on_any(self, event: Event) -> list[Effect]:
        return []

    def on_invoke_enter(self, e: InvokeEnter) -> list[Effect]:
        return self.on_any(e)

    def on_invoke_exit(self, e: InvokeExit) -> list[Effect]:
        return self.on_any(e)

    def on_llm_query_enter(self, e: LLMQueryEnter) -> list[Effect]:
        return self.on_any(e)

    def on_llm_query_complete(self, e: LLMQueryComplete) -> list[Effect]:
        return self.on_any(e)

    def on_tool_call_enter(self, e: ToolCallEnter) -> list[Effect]:
        return self.on_any(e)

    def on_tool_call_complete(self, e: ToolCallComplete) -> list[Effect]:
        return self.on_any(e)


def dispatch(
    event: Event,
    hooks: Sequence[Hook],
    board: Blackboard | None = None,
) -> list[Effect]:
    """Run every hook for the event, validate effects, apply boundary effects.

    Blackboard writes are applied at the event boundary (invisible to the
    event that produced them, visible to the next). Continuation messages are
    refused while the owner stop is active. Returns the remaining effects so
    the caller can act on them (Abort, AddMessages, ...).
    """
    board = board or Blackboard()
    produced: list[Effect] = []
    for hook in hooks:
        produced.extend(getattr(hook, _HANDLERS[type(event)])(event) or [])
    for eff in produced:
        if type(eff) not in ACCEPTS[type(event)]:
            raise InvalidEffectError(
                f"{type(eff).__name__} is not valid at {type(event).__name__}"
            )
    if board.owner_stop.active and any(isinstance(e, AddMessages) for e in produced):
        raise OwnerStopViolation(
            "continuation message refused: owner stop is active "
            f"({board.owner_stop.reason or 'no reason recorded'})"
        )
    applied: list[Effect] = []
    for eff in produced:
        if isinstance(eff, BlackboardWrite):
            board.write(eff.key, eff.value)
        else:
            applied.append(eff)
    return applied


# ── Hook scopes (same-thread nesting) ────────────────────────────────────
_ACTIVE: ContextVar[tuple[Hook, ...]] = ContextVar("dspytools_hooks", default=())


class HookScope:
    """Activate hooks for a block; nested scopes stack (JAZ propagation)."""

    def __init__(self, *hooks: Hook):
        self.hooks = hooks
        self._token = None

    def __enter__(self) -> Self:
        self._token = _ACTIVE.set(_ACTIVE.get() + self.hooks)
        return self

    def __exit__(self, *exc: object) -> None:
        if self._token is not None:
            _ACTIVE.reset(self._token)


def active_hooks() -> tuple[Hook, ...]:
    return _ACTIVE.get()


# ── Built-in hooks ──────────────────────────────────────────────────────
class BudgetPool:
    """Shared cost budget for a whole invoke tree (hard stop on exhaustion)."""

    def __init__(self, cost_budget: float):
        self.cost_budget = float(cost_budget)
        self.spent = 0.0
        self._lock = threading.Lock()

    def spend(self, usd: float) -> None:
        with self._lock:
            self.spent += float(usd)
            if self.spent > self.cost_budget:
                raise BudgetExceededError(
                    f"budget exhausted: spent ${self.spent:.4f} > ${self.cost_budget:.4f}"
                )

    def remaining(self) -> float:
        with self._lock:
            return max(0.0, self.cost_budget - self.spent)


class IterationLimit(Hook):
    """Abort when a run reaches its turn cap."""

    def __init__(self, turns: int):
        self.turns = turns

    def on_llm_query_enter(self, e: LLMQueryEnter) -> list[Effect]:
        if e.iteration >= self.turns:
            return [Abort(f"iteration limit {self.turns} reached")]
        return []


class BudgetHook(Hook):
    """Spend the shared budget on every completed LM call (hard stop).

    The cost comes from ``LLMQueryComplete.data['cost']`` (the DSPy callback
    bridge fills it from the LM history). Raises ``BudgetExceededError`` when
    the pool is exhausted, which aborts the in-flight call chain.
    """

    def __init__(self, pool: BudgetPool):
        self.pool = pool

    def on_llm_query_complete(self, e: LLMQueryComplete) -> list[Effect]:
        try:
            cost = float(e.data.get("cost") or 0.0)
        except (TypeError, ValueError):
            cost = 0.0
        if cost:
            self.pool.spend(cost)
        return []


class RecursionLimit(Hook):
    """Abort when invoke nesting exceeds the cap."""

    def __init__(self, depth: int):
        self.depth = depth

    def on_invoke_enter(self, e: InvokeEnter) -> list[Effect]:
        if e.depth > self.depth:
            return [Abort(f"recursion limit {self.depth} reached at depth {e.depth}")]
        return []


_SECRET_HINTS = ("api_key", "apikey", "token", "secret", "password", "authorization")


def _redact(value: Any) -> Any:
    """Drop secret-looking values from recorded event data."""
    if isinstance(value, dict):
        return {
            k: ("[redacted]" if any(h in str(k).lower() for h in _SECRET_HINTS) else _redact(v))
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact(v) for v in value]
    return value


class EventRecorder(Hook):
    """Append every event to a JSONL file (redacted, thread-safe)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def on_any(self, event: Event) -> list[Effect]:
        record = {
            "ts": time.time(),
            "event": type(event).__name__,
            "run_id": event.run_id,
            "parent_id": event.parent_id,
            "depth": event.depth,
            "iteration": event.iteration,
            "data": _redact(event.data),
        }
        line = json.dumps(record, default=str)
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        return []


class CallbackHook(Hook):
    """Forward every event to a plain callable (bridge to stores/exporters)."""

    def __init__(self, callback: Callable[[Event], None]):
        self._callback = callback

    def on_any(self, event: Event) -> list[Effect]:
        self._callback(event)
        return []


def read_events(path: str | Path) -> list[dict[str, Any]]:
    """Read a recorded event JSONL file back (skips blank/corrupt lines)."""
    events: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


# ── DSPy callback bridge ────────────────────────────────────────────────
_DSPY_EVENT_MAP: dict[tuple[str, str], type[Event]] = {
    ("lm", "start"): LLMQueryEnter,
    ("lm", "end"): LLMQueryComplete,
    ("tool", "start"): ToolCallEnter,
    ("tool", "end"): ToolCallComplete,
}


def translate_dspy_callback(
    kind: str,
    phase: str,
    call_id: str,
    *,
    run_id: str,
    instance: Any = None,
    iteration: int = 0,
    parent_id: str | None = None,
    depth: int = 0,
) -> Event | None:
    """Map one DSPy callback (kind=lm|tool, phase=start|end) to a hook event.

    Only metadata is carried into the event (model name, tool name, call id) -
    never raw prompts, inputs or outputs, so nothing secret can leak into the
    event stream.
    """
    event_cls = _DSPY_EVENT_MAP.get((kind, phase))
    if event_cls is None:
        return None
    data: dict[str, Any] = {"call_id": call_id}
    if kind == "tool":
        data["tool"] = getattr(instance, "name", None) or str(instance)
    elif kind == "lm":
        model = getattr(instance, "model", None)
        if model:
            data["model"] = model
    return event_cls(run_id, parent_id, depth, iteration, data)


class DSPyCallbackBridge:
    """Translate DSPy callbacks into hook events and dispatch them (pure logic).

    Observe-only by construction: DSPy callbacks cannot return values, so an
    ``Abort`` effect is applied by raising ``AbortedError`` into the callback
    chain, which aborts the in-flight DSPy call. Instantiate one bridge per
    child run (the iteration counter is per bridge).
    """

    def __init__(
        self,
        *,
        run_id: str,
        hooks: Sequence[Hook] = (),
        board: Blackboard | None = None,
        parent_id: str | None = None,
        depth: int = 0,
        cost_reader: Callable[[], float] | None = None,
    ):
        self.run_id = run_id
        self.hooks = tuple(hooks)
        self.board = board or Blackboard()
        self.parent_id = parent_id
        self.depth = depth
        self._cost_reader = cost_reader
        self.iteration = 0
        self._lock = threading.Lock()

    def handle(
        self,
        kind: str,
        phase: str,
        call_id: str,
        instance: Any = None,
    ) -> Event | None:
        with self._lock:
            iteration = self.iteration
            if kind == "lm" and phase == "start":
                self.iteration += 1
        event = translate_dspy_callback(
            kind,
            phase,
            call_id,
            run_id=self.run_id,
            instance=instance,
            iteration=iteration,
            parent_id=self.parent_id,
            depth=self.depth,
        )
        if event is None:
            return None
        if self._cost_reader is not None and isinstance(event, LLMQueryComplete):
            try:
                cost = float(self._cost_reader() or 0.0)
            except (TypeError, ValueError):
                cost = 0.0
            if cost:
                event = replace(event, data={**event.data, "cost": cost})
        for eff in dispatch(event, self.hooks, self.board):
            if isinstance(eff, Abort):
                raise AbortedError(eff.error)
        return event


def _last_lm_cost() -> float:
    """Approximate cost of the most recent LM call from the LM history."""
    try:
        from dspytools.core._dspy import dspy

        lm = getattr(dspy.settings, "lm", None)
        entry = (getattr(lm, "history", None) or [{}])[-1]
        return float(entry.get("cost") or 0.0)
    except Exception:  # noqa: BLE001 - cost accounting is best effort
        return 0.0


def make_dspy_callback_bridge(**kwargs: Any) -> Any:
    """Return a real ``dspy.utils.callback.BaseCallback`` wired to the bridge.

    Needs dspy installed; the pure translation is in ``DSPyCallbackBridge``.
    """
    from dspytools.core._dspy import dspy

    kwargs.setdefault("cost_reader", _last_lm_cost)
    logic = DSPyCallbackBridge(**kwargs)
    base = dspy.utils.callback.BaseCallback

    class _Bridge(base):  # type: ignore[misc, valid-type]
        def on_lm_start(self, call_id, instance, inputs):
            logic.handle("lm", "start", call_id, instance)

        def on_lm_end(self, call_id, outputs, exception):
            logic.handle("lm", "end", call_id)

        def on_tool_start(self, call_id, instance, inputs):
            logic.handle("tool", "start", call_id, instance)

        def on_tool_end(self, call_id, outputs, exception):
            logic.handle("tool", "end", call_id)

    return _Bridge()


# ── OpenTelemetry export ────────────────────────────────────────────────
def event_attributes(event: Event) -> dict[str, Any]:
    """Flat, redacted OTel span attributes for one event."""
    attrs: dict[str, Any] = {
        "dspytools.event": type(event).__name__,
        "dspytools.run_id": event.run_id,
        "dspytools.depth": event.depth,
        "dspytools.iteration": event.iteration,
    }
    if event.parent_id:
        attrs["dspytools.parent_id"] = event.parent_id
    for key, value in _redact(event.data).items():
        if isinstance(value, (str, int, float, bool)):
            attrs[f"dspytools.data.{key}"] = value
        else:
            attrs[f"dspytools.data.{key}"] = json.dumps(value, default=str)[:1000]
    return attrs


class OTelExporter(Hook):
    """Export events as OpenTelemetry spans using an injected tracer.

    Spans pair Enter -> Complete/Exit per (run_id, span kind); unpaired events
    become instantaneous spans. The tracer is injected, so this is testable
    with a fake tracer; build a real one with ``make_otel_exporter``.
    """

    _SPAN_KINDS: ClassVar[dict] = {
        InvokeEnter: "invoke",
        LLMQueryEnter: "llm_query",
        ToolCallEnter: "tool_call",
    }
    _END_KINDS: ClassVar[dict] = {
        InvokeExit: "invoke",
        LLMQueryComplete: "llm_query",
        ToolCallComplete: "tool_call",
    }

    def __init__(self, tracer: Any, service_name: str = "dspytools"):
        self._tracer = tracer
        self.service_name = service_name
        self._open: dict[tuple[str, str], Any] = {}
        self._lock = threading.Lock()

    def on_any(self, event: Event) -> list[Effect]:
        attrs = event_attributes(event)
        with self._lock:
            kind = self._SPAN_KINDS.get(type(event))
            if kind is not None:
                span = self._tracer.start_span(f"{kind}:{event.run_id}")
                for key, value in attrs.items():
                    span.set_attribute(key, value)
                self._open[(event.run_id, kind)] = span
                return []
            kind = self._END_KINDS.get(type(event))
            span = self._open.pop((event.run_id, kind), None) if kind else None
            if span is None:
                span = self._tracer.start_span(f"event:{type(event).__name__}")
                for key, value in attrs.items():
                    span.set_attribute(key, value)
            else:
                for key, value in attrs.items():
                    span.set_attribute(key, value)
            span.end()
        return []


def make_otel_exporter(
    endpoint: str | None = None, service_name: str = "dspytools"
) -> OTelExporter:
    """Build an OTelExporter with a real OTLP/HTTP tracer (needs the otel extra)."""
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    resource = Resource.create({"service.name": service_name})
    provider = TracerProvider(resource=resource)
    exporter = OTLPSpanExporter(endpoint=endpoint) if endpoint else OTLPSpanExporter()
    provider.add_span_processor(BatchSpanProcessor(exporter))
    tracer = provider.get_tracer(service_name)
    return OTelExporter(tracer, service_name=service_name)
