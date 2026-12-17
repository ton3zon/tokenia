"""What Tokenia reads and removes in Claude Code's private files (~/.claude). Claude documents none
of it, so a new version may change it: each feature here can be switched off in claude.toml
[internals] (history, terminal, erase, import); off, the feature is unavailable.

Not switchable: `transcript()` tells whether a conversation has started (a turn resumes it or
starts it under its id)."""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

from .base import Exchanges, Snapshot, epoch, json_lines, process_command


def root() -> Path:
    return Path.home() / ".claude"


def project_folder(workspace: str) -> Path:
    """Claude's folder for a workspace: ~/.claude/projects/<path with - for symbols>."""
    return root() / "projects" / re.sub(r"[^A-Za-z0-9]", "-", workspace)


def transcript(native: str) -> Path | None:
    """Claude's file for a conversation: ~/.claude/projects/<folder>/<id>.jsonl, or None before its first turn."""
    return next((root() / "projects").glob(f"*/{native}.jsonl"), None)


# erase ---------------------------------------------------------------------------------------

def forget_project(workspace: str) -> None:
    """Remove Claude's folder for a workspace if it holds nothing but empty folders: even without a
    transcript, Claude makes one and a memory folder in it."""
    forget_project_folder(project_folder(workspace))


def forget_project_folder(folder: Path) -> None:
    if not folder.is_dir() or any(files for _, _, files in os.walk(folder)):
        return  # a folder with anything in it is in use (a session's, or your own): leave all of it
    for path, _, _ in os.walk(folder, topdown=False):
        try:
            os.rmdir(path)  # fails, and so keeps it, if anything is inside
        except OSError:
            pass


def forget_run(workspace: str, native: str | None) -> None:
    """After a headless call: even without a transcript, Claude keeps a note on each sub-agent it
    ran in a folder named after the conversation (this call's own, so it goes), and the project folder."""
    if native:
        shutil.rmtree(project_folder(workspace) / native, ignore_errors=True)
    forget_project(workspace)


def erase_conversation(native: str) -> None:
    """Claude keeps a conversation in ~/.claude: its transcript and a folder of the same name in the
    project folder (sub-agents, tool results), and file-history/, session-env/, tasks/ entries."""
    folders = set()
    for path in (root() / "projects").glob(f"*/{native}.jsonl"):
        folders.add(path.parent)
        path.unlink(missing_ok=True)
    for path in [*(root() / "projects").glob(f"*/{native}"), root() / "file-history" / native,
                 root() / "session-env" / native, root() / "tasks" / native, *(root() / "todos").glob(f"{native}-*.json")]:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)
        elif path.exists() or path.is_symlink():
            path.unlink(missing_ok=True)
    for folder in folders:  # the project folder too, if nothing else is in it now
        forget_project_folder(folder)


# terminal ------------------------------------------------------------------------------------

def running_clis() -> list[dict[str, Any]]:
    """Claude Code's record of each running CLI: ~/.claude/sessions/<pid>.json, with the
    conversation it is on (it follows /resume) and its entrypoint ("cli" for a terminal window,
    "sdk-cli" for `claude -p`, as Tokenia's turns run)."""
    records = []
    for path in (root() / "sessions").glob("*.json"):
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


def window(native: str, seen: Snapshot) -> int | None:
    for record in seen.get("claude", running_clis):
        if record.get("sessionId") != native or record.get("entrypoint") != "cli":
            continue
        pid = record.get("pid")
        # The record of a CLI that crashed stays: its pid must still be a Claude.
        if isinstance(pid, int) and "claude" in process_command(pid):
            return pid
    return None


# history, import -----------------------------------------------------------------------------

def read_history(native: str) -> Exchanges:
    found = Exchanges()
    path = transcript(native)
    for entry in json_lines(path) if path else ():
        if entry.get("type") not in ("user", "assistant") or entry.get("isSidechain") or entry.get("isMeta") \
                or entry.get("isCompactSummary") or entry.get("isVisibleInTranscriptOnly"):  # a compaction's summary
            continue
        message = entry.get("message") or {}
        content = message.get("content")
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content or []
        text = "".join(b.get("text") or "" for b in blocks if isinstance(b, dict) and b.get("type") == "text")
        if entry["type"] == "assistant":
            found.reply(text, message.get("id"))
        elif not any(isinstance(b, dict) and b.get("type") == "tool_result" for b in blocks) \
                and not text.lstrip().startswith(("<command-", "<local-command-", "[Request interrupted")):
            found.user(text, epoch(entry.get("timestamp")))  # not a tool's output, a /command or a note
    return found


def workspace_of(native: str) -> str:
    """The folder a conversation ran in ("" if it doesn't say); LookupError if there is none."""
    path = transcript(native)
    if path is None:
        raise LookupError(native)
    with path.open(errors="replace") as lines:
        for line in lines:
            try:
                cwd = json.loads(line).get("cwd")
            except (json.JSONDecodeError, AttributeError):
                continue
            if isinstance(cwd, str) and cwd:
                return cwd
    return ""
