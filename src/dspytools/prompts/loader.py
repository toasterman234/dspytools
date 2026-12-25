"""Load versioned prompt files shipped under dspytools/prompts/."""

from __future__ import annotations

from pathlib import Path

_PROMPTS_DIR = Path(__file__).resolve().parent
_ADAPTER_MARKER = "<!-- discord-adapter -->"


def _split_frontmatter(raw: str) -> tuple[dict[str, str], str]:
    meta: dict[str, str] = {}
    if not raw.startswith("---"):
        return meta, raw
    lines = raw.splitlines(keepends=True)
    end = None
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            end = i
            break
    if end is None:
        return meta, raw
    for line in lines[1:end]:
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    return meta, "".join(lines[end + 1 :])


def load_prompt(
    prompt_id: str = "ben-pa-react", version: str = "v1.0.0"
) -> tuple[str, str, str]:
    """Return (text, prompt_id, version) for a versioned prompt file.

    YAML frontmatter is stripped. A trailing channel-adapter section (after
    the discord-adapter marker) is not part of the system prompt body.
    """
    path = _PROMPTS_DIR / prompt_id / f"{version}.md"
    raw = path.read_text(encoding="utf-8")
    meta, body = _split_frontmatter(raw)
    if _ADAPTER_MARKER in body:
        body = body.split(_ADAPTER_MARKER, 1)[0]
    return body.strip(), meta.get("prompt_id", prompt_id), meta.get("version", version)


def load_discord_adapter(
    prompt_id: str = "ben-pa-react", version: str = "v1.0.0"
) -> str:
    """Return the Discord channel adapter text stored with the prompt."""
    path = _PROMPTS_DIR / prompt_id / f"{version}.md"
    raw = path.read_text(encoding="utf-8")
    _, body = _split_frontmatter(raw)
    if _ADAPTER_MARKER not in body:
        return ""
    return body.split(_ADAPTER_MARKER, 1)[1].strip()
