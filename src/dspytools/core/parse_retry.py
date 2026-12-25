"""One parse retry at the adapter boundary; never replay executed tools."""

from __future__ import annotations

from contextlib import contextmanager

from dspytools.core._dspy import dspy


class ParseRetryAdapter:
    """Delegate to the configured adapter, retrying one malformed completion."""

    def __init__(self, adapter):
        self.adapter = adapter

    def __getattr__(self, name):
        return getattr(self.adapter, name)

    def __call__(self, lm, lm_kwargs, signature, demos, inputs):
        # Copy top-level mappings; tool objects retain their runtime handles.
        def attempt(options):
            return self.adapter(lm, dict(options), signature, list(demos), dict(inputs))

        try:
            return attempt(lm_kwargs)
        except dspy.AdapterParseError:
            # LM's per-call cache=False bypasses a cached empty response without
            # cloning its history/usage ledger or mutating the configured LM.
            return attempt({**lm_kwargs, "cache": False})


@contextmanager
def parse_retry_context(enabled=True):
    """Scope parse retries to the gateway, without changing global adapters."""
    if not enabled:
        yield
        return
    with dspy.context(adapter=ParseRetryAdapter(dspy.settings.adapter)):
        yield
