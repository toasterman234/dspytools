"""Versioned prompts and the personal-assistant signature."""

from __future__ import annotations

from dspytools.core._dspy import dspy
from dspytools.prompts.loader import load_discord_adapter, load_prompt

PROMPT_TEXT, PROMPT_ID, PROMPT_VERSION = load_prompt("ben-pa-react", "v1.0.1")


class PersonalAssistantSignature(dspy.Signature):
    """Placeholder; replaced with the approved ben-pa-react prompt text."""

    memory_context: str = dspy.InputField(
        desc="Past context from memory, may be empty. A hint, not proof."
    )
    question: str = dspy.InputField(desc="Ben's message, possibly with recent chat.")
    answer: str = dspy.OutputField(
        desc="Direct answer, with sources or 'unknown'/'unverified'."
    )


PersonalAssistantSignature = PersonalAssistantSignature.with_instructions(PROMPT_TEXT)

__all__ = [
    "PROMPT_ID",
    "PROMPT_TEXT",
    "PROMPT_VERSION",
    "PersonalAssistantSignature",
    "load_discord_adapter",
    "load_prompt",
]
