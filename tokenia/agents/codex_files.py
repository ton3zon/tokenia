"""What Tokenia reads in Codex's private files ($CODEX_HOME, ~/.codex). Codex documents none of it,
so a new version may change it: each feature here can be switched off in codex.toml [internals]
(history, terminal, context, import); off, the feature is unavailable. Deleting a conversation
uses `codex delete`, Codex's own command."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from .base import Exchanges, Snapshot, epoch, json_lines


def home() -> Path:
    return Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))


def rollout(native: str) -> Path | None:
    """Codex's file for a conversation: $CODEX_HOME/sessions/<date>/rollout-<time>-<id>.jsonl."""
    return next((home() / "sessions").rglob(f"rollout-*-{native}.jsonl"), None)


# terminal ------------------------------------------------------------------------------------

def writer_lock(native: str) -> Path:
    """Codex locks this file (flock) while a conversation is loaded for writing: by its background
    service for a window (until about a minute after it closes), by a headless turn. A second
    writer is refused ("already has an active writer")."""
    return home() / "thread-writer-locks" / f"{native}.lock"


def window(native: str, seen: Snapshot) -> int | None:
    return seen.holder(writer_lock(native))


# context -------------------------------------------------------------------------------------

def last_context(path: Path) -> dict[str, int | None] | None:
    """The context Codex last counted for a conversation (it counts after each model call and
    after a compaction): what the last call held, and the model's window."""
    found = None
    for entry in json_lines(path):
        item = entry.get("payload") or {}
        if entry.get("type") == "event_msg" and item.get("type") == "token_count" and item.get("info"):
            last = item["info"].get("last_token_usage") or {}
            held = last.get("total_tokens")
            if held is None and "input_tokens" in last:
                held = int(last.get("input_tokens") or 0) + int(last.get("output_tokens") or 0)
            window = item["info"].get("model_context_window")
            found = {"tokens": int(held) if held is not None else None, "window": int(window) if window else None}
        elif entry.get("type") == "compacted":
            found = {"tokens": None, "window": (found or {}).get("window")}  # until Codex counts again
    return found


def context(native: str) -> dict[str, int | None] | None:
    path = rollout(native)
    return last_context(path) if path else None


# history, import -----------------------------------------------------------------------------

# What Codex itself adds as "user" messages: <environment_context>, <turn_aborted>, AGENTS.md files.
ADDED = re.compile(r"<[a-z_]+>|# AGENTS\.md instructions")


def read_history(native: str) -> Exchanges:
    found = Exchanges()
    path = rollout(native)
    for entry in json_lines(path) if path else ():
        item = entry.get("payload") or {}
        if entry.get("type") != "response_item" or item.get("type") != "message":
            continue
        text = "".join(c.get("text") or "" for c in item.get("content") or []
                       if isinstance(c, dict) and c.get("type") in ("input_text", "output_text"))
        if item.get("role") == "assistant":
            found.reply(text)
        elif item.get("role") == "user" and not ADDED.match(text.lstrip()):
            found.user(text, epoch(entry.get("timestamp")))
    return found


def workspace_of(native: str) -> str:
    """The folder a conversation ran in ("" if it doesn't say); LookupError if there is none."""
    path = rollout(native)
    if path is None:
        raise LookupError(native)
    with path.open(errors="replace") as lines:
        try:
            return str(json.loads(next(lines, "{}")).get("payload", {}).get("cwd") or "")
        except (json.JSONDecodeError, AttributeError):
            return ""
