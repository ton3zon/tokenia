"""What Tokenia reads and removes in Cursor Agent's private files (~/.cursor). Cursor documents none
of it, so a new version may change it: each feature here can be switched off in cursor.toml
[internals] (history, terminal, erase, import); off, the feature is unavailable."""

from __future__ import annotations

import datetime as dt
import json
import re
import shutil
from pathlib import Path

from .base import Exchanges, Snapshot, json_lines


def root() -> Path:
    return Path.home() / ".cursor"


def project_folder(workspace: str) -> Path:
    """Cursor's folder for a workspace: ~/.cursor/projects/<path with - for symbols>."""
    return root() / "projects" / re.sub(r"[^A-Za-z0-9]", "-", workspace).strip("-")


def chat_folders(native: str) -> list[Path]:
    """Cursor's folders for a chat: ~/.cursor/chats/<md5 of a workspace>/<chat id>, one per folder it ran in."""
    return sorted((root() / "chats").glob(f"*/{native}"), key=lambda p: p.stat().st_mtime)


# erase ---------------------------------------------------------------------------------------

def erase_chat(native: str) -> None:
    """Cursor keeps a chat twice: ~/.cursor/chats/<md5 of a workspace>/<id> (one per folder it ran
    in) and ~/.cursor/projects/<workspace>/agent-transcripts/<id>."""
    for folder in [*root().glob(f"chats/*/{native}"), *root().glob(f"projects/*/agent-transcripts/{native}")]:
        shutil.rmtree(folder, ignore_errors=True)
        try:
            folder.parent.rmdir()  # only if no other chat is left in it
        except OSError:
            pass


def forget_run(workspace: str, native: str | None, throwaway: bool) -> None:
    """After a headless call: Cursor has no option against keeping chats, so its chat goes, and
    for a throwaway workspace its folder for it (a trust mark, an index log)."""
    if native:
        erase_chat(native)
    if throwaway:
        shutil.rmtree(project_folder(workspace), ignore_errors=True)


# terminal ------------------------------------------------------------------------------------

def window(native: str, seen: Snapshot) -> int | None:
    # A running Cursor keeps its chat's database open, locked as SQLite does, until it quits.
    for folder in chat_folders(native):
        for name in ("store.db", "store.db-shm"):
            pid = seen.holder(folder / name)
            if pid is not None:
                return pid
    return None


# history, import -----------------------------------------------------------------------------

QUERY = re.compile(r"<user_query>\s*(.*?)\s*</user_query>", re.S)
STAMP = re.compile(r"<timestamp>([^<]*)</timestamp>")


def stamp_time(text: str) -> int | None:
    """Cursor's <timestamp>, e.g. "Sunday, Dec 13, 2026, 10:25 PM (UTC-8)", in seconds since 1970."""
    found = STAMP.search(text)
    match = re.fullmatch(r"\w+, (\w+ \d+, \d+, \d+:\d+ [AP]M) \(UTC([+-]\d+)(?::(\d+))?\)", found[1].strip()) if found else None
    if not match:
        return None
    try:
        when = dt.datetime.strptime(match[1], "%b %d, %Y, %I:%M %p")
    except ValueError:
        return None
    hours = int(match[2])
    offset = dt.timedelta(hours=hours, minutes=int(match[3] or 0) * (1 if hours >= 0 else -1))
    return int(when.replace(tzinfo=dt.timezone(offset)).timestamp())


def read_history(native: str) -> Exchanges:
    # Cursor keeps a plain copy of each chat per folder it ran in; the newest has it all.
    copies = (root() / "projects").glob(f"*/agent-transcripts/{native}/{native}.jsonl")
    newest = max(copies, key=lambda p: p.stat().st_mtime, default=None)
    found = Exchanges()
    for entry in json_lines(newest) if newest else ():
        message = entry.get("message") or {}
        text = "".join(b.get("text") or "" for b in message.get("content") or []
                       if isinstance(b, dict) and b.get("type") == "text")
        if entry.get("role") == "assistant":
            found.reply(text)
        elif entry.get("role") == "user":
            query = QUERY.search(text)
            found.user(query[1] if query else STAMP.sub("", text), stamp_time(text))
    return found


def workspace_of(native: str) -> str:
    """The folder a chat ran in last ("" if it doesn't say); LookupError if there is none."""
    folders = chat_folders(native)
    if not folders:
        raise LookupError(native)
    for folder in reversed(folders):
        try:
            cwd = json.loads((folder / "meta.json").read_text()).get("cwd")
        except (OSError, json.JSONDecodeError, AttributeError):
            continue
        if isinstance(cwd, str) and cwd:
            return cwd
    return ""
