"""Codex CLI, through `codex app-server`: JSON-RPC on stdin and stdout. Every turn (a new
conversation's opening one, a headless call's, a compaction) is a thread started or resumed, then
a turn on it, which takes messages while it runs (turn/steer)."""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import signal
from pathlib import Path
from typing import Any, Callable

from . import codex_files as files
from .base import (Exchanges, Outcome, Parser, RunSpec, Snapshot, Usage, Vendor, activity, command_summary, execute,
                   message_text, output, tool_step)

# Codex can't name a conversation before a turn, so a new session's conversation starts with this one.
OPENING = "Tokenia opened this conversation for a session; its work starts with the next message. Reply with just: ok"


# What Codex answers when another process has the conversation loaded for writing.
ACTIVE_WRITER = "already has an active writer"


def toml_string(value: str) -> str:
    # A JSON string without ASCII escaping is also a valid TOML basic string.
    return json.dumps(value, ensure_ascii=False)


def command_line(command: Any) -> str:
    """Codex runs commands as `/bin/bash -lc '<command>'`: the command itself."""
    text = " ".join(command) if isinstance(command, list) else str(command or "")
    for shell in ("/bin/bash -lc ", "bash -lc ", "/bin/sh -c ", "sh -c "):
        if text.startswith(shell):
            try:
                words = shlex.split(text[len(shell):])
                return words[0] if len(words) == 1 else text[len(shell):]
            except ValueError:
                return text[len(shell):]
    return text


def rpc(message: dict[str, Any]) -> str:
    return json.dumps({"jsonrpc": "2.0", **message}) + "\n"


# What every exchange with the app server starts with.
HELLO = rpc({"id": 1, "method": "initialize", "params": {"clientInfo": {"name": "tokenia", "version": "1"}}}) \
    + rpc({"method": "initialized"})


async def ask(executable: str, cwd: str, method: str, params: dict[str, Any] | None = None,
              timeout: float = 60) -> dict[str, Any]:
    """One request to an app server of its own (the quota: account/rateLimits/read); its result."""
    process = await asyncio.create_subprocess_exec(
        executable, "app-server", cwd=cwd, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL, start_new_session=True, limit=16 * 1024 * 1024,
    )
    assert process.stdin is not None and process.stdout is not None

    async def answer() -> dict[str, Any]:
        assert process.stdin is not None and process.stdout is not None
        process.stdin.write((HELLO + rpc({"id": 2, "method": method, **({"params": params} if params else {})})).encode())
        await process.stdin.drain()
        async for line in process.stdout:
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(message, dict) and message.get("id") == 2:
                if message.get("error") is not None:
                    error = message["error"]
                    raise RuntimeError(str((error.get("message") if isinstance(error, dict) else error)
                                           or "Codex refused the request"))
                return message.get("result") or {}
        raise RuntimeError("Codex app-server closed without an answer")

    try:
        return await asyncio.wait_for(answer(), timeout)
    finally:
        if process.returncode is None:
            os.killpg(process.pid, signal.SIGKILL)  # the app server and what it started
        await process.wait()


# Codex's items as activity (base.tool_step); file changes, MCP calls and commands are shaped
# their own way (server_step).
ITEMS = {"webSearch": ("web", "query"), "collabAgentToolCall": ("subagent", "prompt|tool")}
UNNAMED = {"webSearch": "web search", "collabAgentToolCall": "sub-agent"}  # an item that doesn't say yet


def server_step(item: dict[str, Any]) -> tuple[str, Any] | None:
    """An app-server item (camelCase) as an activity's kind and summary; None: not a step."""
    kind = item.get("type")
    if kind == "commandExecution":
        return "command", command_summary(command_line(item.get("command")))
    if kind == "fileChange":
        return "edit", ", ".join(str(c.get("path") or "") for c in item.get("changes") or [] if isinstance(c, dict))
    if kind == "mcpToolCall":
        return "mcp", f"{item.get('server') or ''}.{item.get('tool') or ''}"
    if kind not in ITEMS:
        return None
    step, summary = tool_step(ITEMS, str(kind), item)
    return step, UNNAMED[str(kind)] if summary == kind else summary


PLAN_STATUS = {"inProgress": "in_progress", "completed": "completed", "pending": "pending"}


class CodexParser(Parser):
    """The app server's JSON-RPC, which this parser also drives: once the thread is there, it starts
    the turn (or the compaction), and steers messages into it."""

    def __init__(self, spec: RunSpec) -> None:
        super().__init__()
        self.spec = spec
        self.turn_id: str | None = None
        self.done = False  # the app-server turn ended (or couldn't start)
        self.next_id = 10
        self.compacted = False

    @property
    def takes_input(self) -> bool:
        return not self.done

    @property
    def ready(self) -> bool:
        return self.turn_id is not None

    def input_line(self, text: str) -> str | None:
        self.next_id += 1
        return rpc({"id": self.next_id, "method": "turn/steer", "params": {
            "threadId": self.session_id, "expectedTurnId": self.turn_id, "input": [{"type": "text", "text": text}]}})

    def start_turn(self) -> None:
        spec = self.spec
        if spec.compact:
            self.outbox.append(rpc({"id": 3, "method": "thread/compact/start", "params": {"threadId": self.session_id}}))
            return
        sandbox = ({"type": "dangerFullAccess"} if spec.extra_access == "yolo"
                   else {"type": "workspaceWrite", "writableRoots": spec.scope})
        params = {"threadId": self.session_id, "input": [{"type": "text", "text": message_text(spec)}],
                  "cwd": spec.workspace, "model": spec.model, "approvalPolicy": "never", "sandboxPolicy": sandbox}
        if spec.effort:
            params["effort"] = spec.effort
        self.outbox.append(rpc({"id": 3, "method": "turn/start", "params": params}))

    def fail(self, error: Any) -> None:
        message = error.get("message") if isinstance(error, dict) else error
        self.error = str(message or "Codex reported an error")
        self.done = True

    def server(self, message: dict[str, Any]) -> list[Any]:
        """One JSON-RPC message: an answer, a request from Codex, or a notification."""
        method, params = message.get("method"), message.get("params") or {}
        if "id" in message and method is None:  # an answer to one of our requests
            if message.get("error") is not None:
                if message["id"] in (2, 3):  # the thread or the turn couldn't start
                    self.fail(message["error"])
                elif isinstance(message["id"], int) and message["id"] > 10:
                    self.undelivered += 1  # a steer the turn no longer took (it had just ended)
                return []
            result = message.get("result") or {}
            if message["id"] == 2:
                self.session_id = str((result.get("thread") or {}).get("id") or self.session_id or "")
                self.start_turn()
            elif message["id"] == 3:
                self.turn_id = (result.get("turn") or {}).get("id") or self.turn_id
            return []
        if "id" in message:  # Codex asks something (an approval, a question): no one is there to answer
            self.outbox.append(rpc({"id": message["id"], "error": {"code": -32601, "message": "not answered in Tokenia's turns"}}))
            return []
        if method == "turn/started":
            self.turn_id = (params.get("turn") or {}).get("id") or self.turn_id
        elif method in ("item/started", "item/completed"):
            item = params.get("item") or {}
            if item.get("type") == "contextCompaction" and method == "item/completed":
                self.compacted = True
            if method == "item/completed" and item.get("type") == "agentMessage" and item.get("text"):
                out = self.message_break() + [item["text"]]
                self.wrote_text = True
                return out
            step = server_step(item)
            if step is not None and item.get("id"):
                status = "in_progress"
                if method == "item/completed":
                    code = item.get("exitCode")
                    failed = item.get("status") in ("failed", "declined") or (isinstance(code, int) and code != 0)
                    status = "failed" if failed else "completed"
                return [activity(str(item["id"]), step[0], step[1], status)]
        elif method == "turn/plan/updated":
            return [self.plan([{"text": str(s.get("step") or ""), "status": PLAN_STATUS.get(str(s.get("status")), "pending")}
                               for s in params.get("plan") or [] if isinstance(s, dict)])]
        elif method == "thread/tokenUsage/updated":
            usage = params.get("tokenUsage") or {}
            last = usage.get("last") or {}
            self.usage = self.usage or Usage()
            self.usage.add(Usage(input_tokens=int(last.get("inputTokens") or 0), output_tokens=int(last.get("outputTokens") or 0),
                                 cached_tokens=int(last.get("cachedInputTokens") or 0),
                                 reasoning_tokens=int(last.get("reasoningOutputTokens") or 0)))
            window = usage.get("modelContextWindow")
            if not self.spec.compact:  # a compaction's call read the old conversation: its size is not the new one
                self.context = {"tokens": int(last.get("totalTokens") or 0), "window": int(window) if window else None}
        elif method == "error" and not params.get("willRetry"):
            error = params.get("error") or {}
            if error.get("codexErrorInfo") == "usageLimitExceeded":
                self.limit = {}
            self.fail(error)
        elif method == "thread/status/changed" and self.spec.compact and self.compacted and self.turn_id is None \
                and (params.get("status") or {}).get("type") == "idle":
            self.done = True  # a compaction with no turn of its own: idle is its end (else turn/completed is)
        elif method == "turn/completed":
            turn = params.get("turn") or {}
            if turn.get("status") == "failed" and not self.error:
                self.fail(turn.get("error") or "the turn failed")
            elif turn.get("status") == "interrupted" and not self.error:
                self.fail("Codex interrupted the turn")
            self.done = True
        return []

    def feed(self, event: dict[str, Any]) -> list[Any]:
        return self.server(event)


def header_variables(spec: RunSpec) -> dict[str, dict[str, str]]:
    """Each MCP server's headers as header name -> environment variable name."""
    return {
        # "TOKEN" in the name: Codex leaves such variables out of the shell its commands run in.
        name: {header: f"TOKENIA_MCP_TOKEN_{i}_{j}" for j, header in enumerate(server.get("headers") or {})}
        for i, (name, server) in enumerate(spec.mcp_servers.items())
    }


class Codex(Vendor):
    name = "codex"

    def prepare(self, spec: RunSpec, config: Any) -> dict[str, str]:
        # Header values travel in Codex's environment, not on its command line (which any user
        # can see); their names keep them out of the environment of the agent's own commands.
        env = {}
        for name, variables in header_variables(spec).items():
            headers = spec.mcp_servers[name].get("headers") or {}
            env.update({variable: headers[header] for header, variable in variables.items()})
        return env

    def command(self, spec: RunSpec, executable: str) -> list[str]:
        # The thread's folder, sandbox and model go in its requests (stdin_text, the parser).
        argv = [executable, "app-server"]
        if spec.extra_access == "ro":
            argv += ["-c", 'web_search="live"']
        return argv + self.mcp_options(spec)

    @staticmethod
    def mcp_options(spec: RunSpec) -> list[str]:
        argv = []
        for name, variables in header_variables(spec).items():
            key = f"mcp_servers.{name}"
            argv += ["-c", f"{key}.url={toml_string(spec.mcp_servers[name]['url'])}",
                     "-c", f'{key}.default_tools_approval_mode="approve"']
            if spec.mcp_servers[name].get("timeout"):
                argv += ["-c", f"{key}.tool_timeout_sec={float(spec.mcp_servers[name]['timeout']):g}"]
            if variables:
                table = ", ".join(f"{toml_string(h)} = {toml_string(v)}" for h, v in variables.items())
                argv += ["-c", f"{key}.env_http_headers={{{table}}}"]
        return argv

    def window(self, native: str, seen: Snapshot) -> int | None:
        return files.window(native, seen)

    async def context(self, native: str) -> dict[str, int | None] | None:
        return await asyncio.to_thread(files.context, native)

    compacts = True
    opens_with_turn = True
    open_elsewhere = ACTIVE_WRITER
    instructions_in_message = True
    shows_activity = True
    tells_context = True

    async def compact_session(self, spec: RunSpec, executable: str, env: dict[str, str],
                              on_delta: Callable[[Any], None]) -> Outcome:
        # A turn whose work is thread/compact/start (spec.compact: the parser sends it).
        if not spec.resume_id:
            return Outcome(error="the session has no conversation to compact yet")
        return await execute(self, spec, executable, on_delta, env)

    async def history(self, native: str, executable: str, workspace: str, home: Path | None) -> Exchanges:
        found = await asyncio.to_thread(files.read_history, native)
        # The turn Tokenia opens a session's conversation with is not part of its work.
        found.items = [item for item in found.items if item["user"] != OPENING]
        return found

    async def erase(self, native: str, executable: str) -> None:
        # Codex keeps a conversation in its rollout file and in its own databases (thread history,
        # thread list): only `codex delete` removes it from all of them.
        code, out, err = await output([executable, "delete", "--force", native], timeout=self.command_timeout)
        if code != 0 and files.rollout(native) is not None:  # not already gone
            raise RuntimeError((err or out).strip()[-300:] or "codex delete failed")

    async def create(self, workspace: str, executable: str, model: str | None) -> str:
        spec = RunSpec(vendor=self.name, model=model or "", effort="low", prompt=OPENING, workspace=workspace,
                       scope=[], instructions=None, extra_access="none", resume_id=None, timeout=self.command_timeout)
        outcome = await execute(self, spec, executable, lambda _: None)
        if outcome.error or not outcome.session_id:
            raise RuntimeError(outcome.error or "Codex started no conversation")
        return outcome.session_id

    async def locate(self, native: str, executable: str) -> str:
        return files.workspace_of(native)

    def interactive(self, spec: RunSpec, executable: str) -> list[str]:
        argv = [executable, "-C", spec.workspace]
        for directory in spec.scope:
            argv += ["--add-dir", directory]
        if spec.model:
            argv += ["-m", spec.model]
        return argv + self.mcp_options(spec) + ["resume", spec.resume_id or ""]

    def stdin_text(self, spec: RunSpec) -> str:
        # The thread (resumed or new); the parser starts the turn once it is there.
        thread = {"cwd": spec.workspace, "model": spec.model, "approvalPolicy": "never",
                  "sandbox": "danger-full-access" if spec.extra_access == "yolo" else "workspace-write"}
        if spec.resume_id:
            request = {"id": 2, "method": "thread/resume", "params": {"threadId": spec.resume_id, **thread}}
        else:
            request = {"id": 2, "method": "thread/start", "params": {**thread, "ephemeral": spec.ephemeral}}
        return HELLO + rpc(request)

    stdin_open = True  # the turn's requests and messages go in while it runs; closed when it ends

    steers = True

    def parser(self, spec: RunSpec) -> Parser:
        return CodexParser(spec)
