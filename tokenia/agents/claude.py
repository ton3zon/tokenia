"""Claude Code CLI (`claude -p --output-format stream-json`)."""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from . import claude_files as files
from .base import (PART, Exchanges, Outcome, Parser, RunSpec, Snapshot, Usage, Vendor, activity, ended, execute,
                   tool_step, write_private)

READ_TOOLS = ["Read", "Grep", "Glob", "WebSearch", "WebFetch"]
# Off in Tokenia's turns. Timers and watchers die with the turn's process (the caller schedules
# later work instead, e.g. with a wake-up tool of its own); the other two act outside the caller, on the account.
OFF_TOOLS = ["CronCreate", "CronDelete", "CronList", "ScheduleWakeup", "Monitor", "RemoteTrigger", "PushNotification"]


# Claude Code's tools as activity (base.tool_step); MCP tools are mcp__<server>__<tool>.
TOOLS = {
    "Bash": ("command", "command"),
    "Edit": ("edit", "file_path"), "MultiEdit": ("edit", "file_path"), "Write": ("edit", "file_path"),
    "NotebookEdit": ("edit", "notebook_path"),
    "Read": ("read", "file_path"), "Grep": ("read", "pattern in path"), "Glob": ("read", "pattern in path"),
    "WebSearch": ("web", "query"), "WebFetch": ("web", "url"),
    "Agent": ("subagent", "description|subagent_type"), "Task": ("subagent", "description|subagent_type"),
}
PLAN_TOOLS = {"TodoWrite", "TaskCreate", "TaskUpdate", "TaskList", "TaskGet"}
QUIET_TOOLS = {"ToolSearch"}  # the agent's own bookkeeping, not a step
LIMIT_WINDOWS = {"five_hour": "5h", "seven_day": "weekly", "seven_day_opus": "weekly", "seven_day_sonnet": "weekly"}


def claude_step(name: str, given: dict[str, Any]) -> tuple[str, Any]:
    """A tool call as an activity's kind and one-line summary: what it does, never its output."""
    if name.startswith("mcp__"):
        server, _, tool = name[5:].partition("__")
        return "mcp", f"{server}.{tool}"
    return tool_step(TOOLS, name, given)


def user_line(text: str) -> str:
    """A message as Claude reads it on stdin (--input-format stream-json)."""
    return json.dumps({"type": "user", "message": {"role": "user", "content": text}}) + "\n"


class ClaudeParser(Parser):
    def __init__(self, grace: float = 120.0) -> None:
        super().__init__()
        self.grace = grace  # seconds Claude may take to take up background work that ended
        self.tools: dict[str, dict[str, Any]] = {}  # tool_use id -> its activity, while it runs
        self.backgrounded: dict[str, str] = {}  # tool_use id -> background task id
        self.steps: dict[str, dict[str, str]] = {}  # the plan (TaskCreate/TaskUpdate): task id -> step
        self.creating: dict[str, str] = {}  # TaskCreate's tool_use id -> its subject, until its id comes
        self.replied = False  # the turn's result came, and Claude read no message since
        self.sent, self.read = 1, 0  # messages on its input (the turn's own first), and those it read
        self.woken_at: float | None = None  # when background work ended, until Claude answers it
        self.model: str | None = None  # the main agent's model, as its calls report it
        self.held: int | None = None  # the main agent's context after its last call, in tokens

    @property
    def takes_input(self) -> bool:
        # Claude goes on after its result while background work runs, and answers each piece's end
        # with another result: until then the turn is open, and a message is answered at once.
        if self.woken_at is not None and time.monotonic() - self.woken_at > self.grace:
            return False  # a piece of work ended and Claude didn't take it up: nothing more will come
        if self.read < self.sent:
            return True  # a message sent in isn't read yet: Claude will answer it
        return not self.replied or bool(self.running) and not self.error

    def given_input(self) -> None:
        self.sent += 1

    def input_line(self, text: str) -> str:
        return user_line(text)

    @staticmethod
    def replayed(event: dict[str, Any]) -> bool:
        """A message from Claude's input, echoed as it reads it (--replay-user-messages): plain text,
        not a tool's result, not a sub-agent's."""
        if event.get("parent_tool_use_id"):
            return False
        content = (event.get("message") or {}).get("content")
        if isinstance(content, str):
            return True
        return isinstance(content, list) and bool(content) and all(
            isinstance(b, dict) and b.get("type") == "text" for b in content)

    def call(self, message: dict[str, Any]) -> None:
        """One of the main agent's model calls: its context is what it read plus what it wrote."""
        usage = message.get("usage") or {}
        if usage:
            self.held = sum(int(usage.get(k) or 0) for k in ("input_tokens", "cache_creation_input_tokens",
                                                              "cache_read_input_tokens", "output_tokens"))
        self.model = str(message.get("model") or self.model or "")

    def window(self, event: dict[str, Any]) -> int | None:
        """The main model's context window, from the turn's result (each model used has its own)."""
        models = {k: v for k, v in (event.get("modelUsage") or {}).items() if isinstance(v, dict)}
        found = models.get(self.model or "") or next((v for k, v in models.items() if self.model and k.startswith(self.model)), None)
        windows = [int(v.get("contextWindow") or 0) for v in ([found] if found else models.values())]
        return max(windows, default=0) or None

    def started(self, block: dict[str, Any], parent: str | None) -> list[Any]:
        name, given, key = str(block.get("name") or ""), block.get("input") or {}, str(block.get("id") or "")
        if name in QUIET_TOOLS or not key:
            return []
        if name in PLAN_TOOLS:
            if name == "TodoWrite":
                return [self.plan([{"text": str(t.get("content") or ""), "status": str(t.get("status") or "pending")}
                                   for t in given.get("todos") or [] if isinstance(t, dict)])]
            if name == "TaskCreate":
                self.creating[key] = str(given.get("subject") or given.get("description") or "")
            elif name == "TaskUpdate" and str(given.get("taskId")) in self.steps:
                step = self.steps[str(given["taskId"])]
                if given.get("status") == "deleted":
                    self.steps.pop(str(given["taskId"]))
                else:
                    step["status"] = str(given.get("status") or step["status"])
                    step["text"] = str(given.get("subject") or step["text"])
                return [self.plan(list(self.steps.values()))]
            return []
        kind, summary = claude_step(name, given)
        self.tools[key] = activity(key, kind, summary, parent=parent)
        return [self.tools[key]]

    def finished(self, block: dict[str, Any]) -> list[Any]:
        key = str(block.get("tool_use_id") or "")
        if key in self.creating:  # "Task #3 created successfully: …"
            found = re.search(r"#(\d+)", str(block.get("content") or ""))
            subject = self.creating.pop(key)
            if found and not block.get("is_error"):
                self.steps[found[1]] = {"text": subject, "status": "pending"}
                return [self.plan(list(self.steps.values()))]
            return []
        if key in self.backgrounded or key not in self.tools:
            return []  # a background job or sub-agent ends with its task, not with this answer
        return [ended(self.tools.pop(key), bool(block.get("is_error")))]

    def task(self, event: dict[str, Any]) -> list[Any]:
        """Claude's background tasks (sub-agents, run_in_background commands)."""
        task_id, key = str(event.get("task_id") or ""), str(event.get("tool_use_id") or "")
        if event.get("subtype") == "task_started" and task_id:
            if key:
                self.backgrounded[key] = task_id
            step = self.tools.get(key)
            kind = step["kind"] if step else "subagent" if event.get("task_type") == "local_agent" else "command"
            self.running[task_id] = {"kind": kind, "summary": step["summary"] if step else str(event.get("description") or "")}
        elif event.get("subtype") == "task_notification" and task_id:
            self.running.pop(task_id, None)
            if self.replied:  # Claude takes it up with another result
                self.replied, self.woken_at = False, time.monotonic()
            self.backgrounded.pop(key, None)
            if key in self.tools:
                return [ended(self.tools.pop(key), event.get("status") != "completed")]
        return []

    def feed(self, event: dict[str, Any]) -> list[Any]:
        kind = event.get("type")
        if isinstance(event.get("session_id"), str):
            self.session_id = event["session_id"]
        if kind in ("assistant", "stream_event"):
            self.woken_at = None
        if kind == "assistant" and not event.get("parent_tool_use_id"):
            self.call(event.get("message") or {})
        if kind == "user" and event.get("isReplay") is not False and self.replayed(event):
            self.read += 1  # Claude read a message from its input: an answer (a result) follows
            self.replied = False
            return []
        if kind in ("assistant", "user"):
            content = (event.get("message") or {}).get("content")
            out: list[Any] = []
            for block in content if isinstance(content, list) else []:
                if isinstance(block, dict) and block.get("type") == "tool_use" and kind == "assistant":
                    out += self.started(block, event.get("parent_tool_use_id"))
                elif isinstance(block, dict) and block.get("type") == "tool_result" and kind == "user":
                    out += self.finished(block)
            return out
        if kind == "system" and event.get("subtype") in ("task_started", "task_notification"):
            return self.task(event)
        if kind == "system" and event.get("subtype") == "compact_boundary":  # compacted, by request or on its own
            after = (event.get("compact_metadata") or {}).get("post_tokens")
            self.held = int(after) if isinstance(after, (int, float)) else None
            self.context = {"tokens": self.held, "window": None}
            return []
        if kind == "rate_limit_event":
            info = event.get("rate_limit_info") or {}
            if info.get("status") == "rejected":  # the plan's limit: the turn can't go on
                window = LIMIT_WINDOWS.get(str(info.get("rateLimitType") or ""))
                self.limit = {**({"window": window} if window else {}),
                              **({"resets_at": int(info["resetsAt"])} if info.get("resetsAt") else {})}
            return []
        if kind == "stream_event":
            inner = event.get("event") or {}
            if inner.get("type") == "content_block_start" and (inner.get("content_block") or {}).get("type") == "text":
                return self.message_break()
            delta = inner.get("delta") or {}
            if inner.get("type") == "content_block_delta" and delta.get("type") == "text_delta":
                text = delta.get("text") or ""
                if text:
                    self.wrote_text = True
                return [text]
        elif kind == "result":
            usage = event.get("usage") or {}
            cached = int(usage.get("cache_read_input_tokens") or 0)
            self.usage = Usage(
                input_tokens=int(usage.get("input_tokens") or 0)
                + int(usage.get("cache_creation_input_tokens") or 0)
                + cached,
                output_tokens=int(usage.get("output_tokens") or 0),
                cached_tokens=cached,
                reasoning_tokens=int((usage.get("output_tokens_details") or {}).get("thinking_tokens") or 0),
            )
            if event.get("is_error") or event.get("subtype") not in (None, "success"):
                self.error = str(event.get("result") or event.get("subtype") or "Claude reported an error")
            if self.held is not None or self.context is not None:
                self.context = {"tokens": self.held, "window": self.window(event)}
            self.replied = True
            return [PART]
        return []


class Claude(Vendor):
    name = "claude"

    @staticmethod
    def mcp_config(spec: RunSpec) -> Path:
        return Path(spec.private or "") / "mcp.json"

    @staticmethod
    def instructions_file(spec: RunSpec) -> Path:
        return Path(spec.private or "") / "instructions.md"

    def prepare(self, spec: RunSpec, config: Any) -> dict[str, str]:
        if spec.instructions:
            # A file, not an argument: Linux refuses any argument over 128 KiB, and `ps` shows them.
            write_private(self.instructions_file(spec), spec.instructions)
        if spec.mcp_servers:
            servers = {
                name: {"type": "http", "url": server["url"], "headers": server.get("headers") or {}}
                for name, server in spec.mcp_servers.items()
            }
            write_private(self.mcp_config(spec), json.dumps({"mcpServers": servers}))
        timeouts = [s["timeout"] for s in spec.mcp_servers.values() if s.get("timeout")]
        # One setting for all of a turn's servers: the longest one asked for, in milliseconds.
        return {"MCP_TOOL_TIMEOUT": str(int(max(timeouts) * 1000))} if timeouts else {}

    def command(self, spec: RunSpec, executable: str) -> list[str]:
        argv = [
            executable, "-p",
            # Messages come as JSON lines on stdin, which stays open while the turn runs: more of
            # them can come in mid-turn (Inbox), and closing it ends the turn.
            "--input-format", "stream-json", "--replay-user-messages",
            "--output-format", "stream-json", "--verbose", "--include-partial-messages",
            "--model", spec.model,
            # Re-read the system prompt every turn so changed instructions apply.
            "--system-prompt-snapshot", "off",
        ]
        if spec.effort:
            argv += ["--effort", spec.effort]
        if spec.resume_id:
            argv += self.conversation(spec.resume_id)
        if spec.ephemeral:
            argv.append("--no-session-persistence")  # no transcript under ~/.claude
        for directory in spec.scope:
            argv += ["--add-dir", directory]
        if spec.instructions:
            argv += ["--append-system-prompt-file", str(self.instructions_file(spec))]
        if spec.mcp_servers:
            # Only the session's own servers; the file keeps their headers off the command line.
            argv += ["--mcp-config", str(self.mcp_config(spec)), "--strict-mcp-config"]
        argv += ["--disallowedTools", ",".join(OFF_TOOLS)]
        tool = spec.permission_tool
        if tool and tool["server"] in spec.mcp_servers:
            # Claude asks this tool what a person would have been asked: approvals outside yolo, and
            # its AskUserQuestion questions (offered in -p mode only with such a tool), yolo or not.
            argv += ["--permission-prompt-tool", f"mcp__{tool['server']}__{tool['tool']}"]
        if spec.extra_access == "yolo":
            argv.append("--dangerously-skip-permissions")
        else:
            argv += ["--permission-mode", "acceptEdits"]
            allowed = (READ_TOOLS if spec.extra_access == "ro" else []) + [f"mcp__{name}" for name in spec.mcp_servers]
            if allowed:
                argv += ["--allowedTools", *allowed]
        return argv

    @staticmethod
    def conversation(native: str) -> list[str]:
        # A session's id is chosen when it is made; Claude starts the conversation under it on the first turn.
        return ["--resume" if files.transcript(native) else "--session-id", native]

    def forget(self, spec: RunSpec, session_id: str | None) -> None:
        files.forget_run(spec.workspace, session_id)

    compacts = True
    compacts_with_instructions = True
    takes_permission_tool = True
    shows_activity = True
    tells_context = True
    steers = True
    stdin_open = True  # stream-json: the turn's message, then any sent while it runs

    def stdin_text(self, spec: RunSpec) -> str:
        return user_line(spec.prompt)

    async def compact_session(self, spec: RunSpec, executable: str, env: dict[str, str],
                              on_delta: Callable[[Any], None]) -> Outcome:
        # Claude's own /compact, as a turn: it takes what to focus on, as in the CLI.
        spec.prompt = f"/compact {spec.prompt}".strip()
        return await execute(self, spec, executable, on_delta, env)

    async def create(self, workspace: str, executable: str, model: str | None) -> str:
        return str(uuid.uuid4())

    async def erase(self, native: str, executable: str) -> None:
        files.erase_conversation(native)

    async def history(self, native: str, executable: str, workspace: str, home: Path | None) -> Exchanges:
        return await asyncio.to_thread(files.read_history, native)

    def window(self, native: str, seen: Snapshot) -> int | None:
        return files.window(native, seen)

    async def locate(self, native: str, executable: str) -> str:
        return files.workspace_of(native)

    def interactive(self, spec: RunSpec, executable: str) -> list[str]:
        argv = [executable, *self.conversation(spec.resume_id or "")]
        if spec.model:
            argv += ["--model", spec.model]
        for directory in spec.scope:
            argv += ["--add-dir", directory]
        if spec.instructions:
            argv += ["--append-system-prompt-file", str(self.instructions_file(spec))]
        if spec.mcp_servers:  # added to your own servers; you approve their tools as usual
            argv += ["--mcp-config", str(self.mcp_config(spec))]
        return argv

    def parser(self, spec: RunSpec) -> Parser:
        return ClaudeParser(self.background_grace)
