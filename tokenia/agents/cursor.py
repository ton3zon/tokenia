"""Cursor Agent CLI (`agent --print --output-format stream-json`)."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import Any

from . import cursor_files as files
from .base import NATIVE_ID, Exchanges, Parser, RunSpec, Snapshot, Usage, Vendor, activity, message_text, output, tool_step



# Cursor's tools as activity (base.tool_step): each call is {"<name>ToolCall": {"args", "result"}}.
TOOLS = {
    "shell": ("command", "command"),
    "read": ("read", "path"), "grep": ("read", "pattern in path"), "glob": ("read", "globPattern in targetDirectory"),
    "ls": ("read", "path"),
    "edit": ("edit", "path"), "write": ("edit", "path"), "delete": ("edit", "path"),
    "webSearch": ("web", "searchTerm|query"), "webFetch": ("web", "url"),
    "task": ("subagent", "description|prompt"),
    "mcp": ("mcp", "toolName|name"),
}
TODO_STATUS = {"TODO_STATUS_COMPLETED": "completed", "TODO_STATUS_IN_PROGRESS": "in_progress"}


def call_key(call_id: str) -> str:
    """Cursor's call ids hold a newline and run long: a short stable key for the activity's id."""
    return hashlib.sha1(call_id.encode()).hexdigest()[:16]


class CursorParser(Parser):
    def tool(self, event: dict[str, Any]) -> list[Any]:
        """A tool call starting or ending, as activity; its to-do list as a plan."""
        call = event.get("tool_call") or {}
        name = next((key for key in call if key.endswith("ToolCall")), None)
        if name is None or not event.get("call_id"):
            return []
        body = call[name] if isinstance(call[name], dict) else {}
        given = body.get("args") if isinstance(body.get("args"), dict) else {}
        tool = name[: -len("ToolCall")]
        if tool == "updateTodos":
            if event.get("subtype") != "completed":
                return []
            todos = given.get("todos") or []
            return [self.plan([{"text": str(t.get("content") or ""), "status": TODO_STATUS.get(str(t.get("status")), "pending")}
                               for t in todos if isinstance(t, dict)])]
        kind, summary = tool_step(TOOLS, tool, given)
        status = "in_progress"
        if event.get("subtype") == "completed":
            result = body.get("result") if isinstance(body.get("result"), dict) else {}
            status = "failed" if "failure" in result or "error" in result else "completed"
        return [activity(call_key(str(event["call_id"])), kind, summary, status)]

    def feed(self, event: dict[str, Any]) -> list[Any]:
        kind = event.get("type")
        if isinstance(event.get("session_id"), str):
            self.session_id = event["session_id"]
        if kind == "tool_call":
            return self.tool(event)
        if kind == "assistant":
            # With --stream-partial-output, deltas carry timestamp_ms; the full
            # message repeated afterwards carries model_call_id (or neither).
            if "timestamp_ms" not in event or "model_call_id" in event:
                return []
            content = (event.get("message") or {}).get("content") or []
            text = "".join(part.get("text", "") for part in content if isinstance(part, dict))
            if text:
                self.wrote_text = True
            return [text]
        if kind == "result":
            usage = event.get("usage") or {}
            cached = int(usage.get("cacheReadTokens") or 0)
            self.usage = Usage(
                input_tokens=int(usage.get("inputTokens") or 0) + cached + int(usage.get("cacheWriteTokens") or 0),
                output_tokens=int(usage.get("outputTokens") or 0),
                cached_tokens=cached,
                reasoning_tokens=int(usage.get("reasoningTokens") or 0),
            )
            if event.get("is_error") or event.get("subtype") not in (None, "success"):
                self.error = str(event.get("result") or event.get("subtype") or "Cursor reported an error")
            elif not self.wrote_text and isinstance(event.get("result"), str) and event["result"]:
                # Seen live: a turn whose answer came in no streamed piece, only here.
                self.wrote_text = True
                return [event["result"]]
        return []


class Cursor(Vendor):
    name = "cursor"
    shows_activity = True
    instructions_in_message = True  # it has no system-prompt option
    supports_mcp = False  # only mcp.json in the workspace or home folder, no option per run

    def command(self, spec: RunSpec, executable: str) -> list[str]:
        argv = [
            executable, "--print",
            "--output-format", "stream-json", "--stream-partial-output",
            "--model", spec.model,
            "--workspace", spec.workspace, "--trust",
        ]
        if spec.resume_id:
            argv += ["--resume", spec.resume_id]
        for directory in spec.scope:
            argv += ["--add-dir", directory]
        if spec.extra_access == "yolo":
            argv += ["--yolo", "--sandbox", "disabled"]
        else:
            # Cursor's sandbox reads anywhere already; `ro` adds nothing here.
            argv += ["--sandbox", "enabled"]
        return argv

    def stdin_text(self, spec: RunSpec) -> str:
        return message_text(spec)

    def forget(self, spec: RunSpec, session_id: str | None) -> None:
        files.forget_run(spec.workspace, session_id if session_id and NATIVE_ID.fullmatch(session_id) else None,
                         spec.throwaway)

    async def erase(self, native: str, executable: str) -> None:
        files.erase_chat(native)

    async def history(self, native: str, executable: str, workspace: str, home: Path | None) -> Exchanges:
        return await asyncio.to_thread(files.read_history, native)

    def window(self, native: str, seen: Snapshot) -> int | None:
        return files.window(native, seen)

    async def create(self, workspace: str, executable: str, model: str | None) -> str:
        code, out, err = await output([executable, "create-chat"], cwd=workspace, timeout=self.command_timeout)
        native = out.strip().splitlines()[-1].strip() if out.strip() else ""
        if code != 0 or not NATIVE_ID.fullmatch(native):
            raise RuntimeError((err or out).strip()[-300:] or "cursor create-chat gave no chat id")
        return native

    async def locate(self, native: str, executable: str) -> str:
        return files.workspace_of(native)

    def interactive(self, spec: RunSpec, executable: str) -> list[str]:
        argv = [executable, "--resume", spec.resume_id or "", "--workspace", spec.workspace]
        if spec.model:
            argv += ["--model", spec.model]
        for directory in spec.scope:
            argv += ["--add-dir", directory]
        return argv

    def parser(self, spec: RunSpec) -> Parser:
        return CursorParser()
