# ruff: noqa: BLE001, S110, UP031
# Transport failures are best-effort; preserve existing Discord behavior.
"""Dspy gateway - Discord transport in front of the dspytools agent on the OVH VPS."""

import asyncio
import json
import re
import subprocess
import time
from pathlib import Path

import discord

BASE = Path(__file__).parent
HIST = BASE / "history.json"
DSPYTOOLS = "/home/ubuntu/dspytools-venv/bin/dspytools"
NO_MENTION_CHANNELS = {1585197976622469142}  # #general: answer without a tag
AGENT_NAME = "gw-agent"
OWNER_ID = 701157584895475794  # Ben (Frozo915)
ANSI = re.compile(r"\x1b\[[0-9;]*m")
INSTRUCTIONS = 'Channel: Discord. Keep the reply to 3 sentences or fewer unless Ben asks for detail. A trailing source: line is optional for casual chat or jokes unless Ben requests attribution; for factual or tool-derived claims cite only sources actually used. Never invent a source. Ping Ben only when it matters. Answer only the CURRENT MESSAGE FROM BEN. Prior chat is context, not a task to resume, unless that current message explicitly refers to an earlier request. Never promise a future action or claim a completed action without a tool receipt in this turn. The board means tools["dspy-agent-board"], not Stately Board. Call search, skills and describe directly, not as paths inside call.'

history = {}
if HIST.exists():
    try:
        history = json.loads(HIST.read_text())
    except Exception:
        history = {}


def save_history():
    HIST.write_text(json.dumps(history))


def run_agent(question: str) -> str:
    proc = subprocess.run(
        [
            DSPYTOOLS,
            "agent",
            "run",
            AGENT_NAME,
            question,
            "--max-iters",
            "10",
            "--top-k",
            "6",
            "--trajectory",
            "--show-tools",
            "--async-memory-save",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
    )
    out = ANSI.sub("", (proc.stdout or "") + "\n" + (proc.stderr or ""))
    try:
        (BASE / "logs").mkdir(exist_ok=True)
        (BASE / "logs" / ("run_" + time.strftime("%Y%m%d_%H%M%S") + ".log")).write_text(
            out
        )
    except Exception:
        pass
    if "  Answer: " in out:
        ans = out.split("  Answer: ", 1)[1].split("\n  Termination:", 1)[0]
        return ans.strip()[:1900] or "(empty answer)"
    tail = out.strip().splitlines()[-6:]
    detail = " | ".join(tail) if tail else "no output"
    return ("agent failed (exit %s): %s" % (proc.returncode, detail))[:400]


agent_lock = asyncio.Lock()
intents = discord.Intents.default()
intents.message_content = True
client = discord.Client(intents=intents)


@client.event
async def on_ready():
    print("ready as", client.user, flush=True)


@client.event
async def on_message(msg):
    if msg.author.bot or msg.author.id != OWNER_ID:
        return
    if (
        client.user not in msg.mentions
        and not isinstance(msg.channel, discord.DMChannel)
        and getattr(msg.channel, "id", None) not in NO_MENTION_CHANNELS
    ):
        return
    text = msg.content.replace("<@" + str(client.user.id) + ">", "").strip()
    key = str(msg.channel.id)
    hist = history.setdefault(key, [])
    ctx = "\n".join(hist[-6:])
    q = (
        INSTRUCTIONS
        + "\n\nPrior chat context (older messages; do not resume them unless the current message refers to them):\n"
        + (ctx or "(new)")
        + "\n\n[CURRENT MESSAGE FROM BEN]\n"
        + text
        + "\n[END CURRENT MESSAGE]"
    )
    try:
        await msg.add_reaction("👀")
    except Exception:
        pass

    t0 = time.time()

    async def _run_locked():
        async with agent_lock:
            try:
                return await asyncio.to_thread(run_agent, q)
            except subprocess.TimeoutExpired:
                return "brain fart: the agent timed out before answering."
            except Exception:
                return "brain fart: the agent failed before answering."

    reply = None
    try:
        async with msg.channel.typing():
            reply = await _run_locked()
    except Exception:
        if reply is None:
            reply = await _run_locked()
    if reply is None:
        reply = await _run_locked()
    elapsed = time.time() - t0
    print(
        "[%s] in=%dc -> out=%dc in %.1fs"
        % (time.strftime("%H:%M:%S"), len(text), len(reply), elapsed),
        flush=True,
    )
    hist += [msg.author.display_name + ": " + text, "me: " + reply]
    del hist[:-12]
    save_history()
    await msg.reply(reply[:2000], mention_author=False)


if __name__ == "__main__":
    client.run((BASE / "token").read_text().strip())
