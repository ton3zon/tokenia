"""OpenCode CLI (`opencode run --format json`), calling Tokenia's own chat models.

Each session gets its own OpenCode data folder (RunSpec.home): its config, its
conversation database and its instruction files. OpenCode compares a session's
instructions with the ones it last saw and tells the model when they change.
OpenCode has no sandbox of its own, so unless extra_access is yolo the whole CLI
runs inside bwrap: the system read-only, the workspace, scope and home writable.
A turn runs on a private `opencode serve` (in the sandbox, where its tools run),
followed by `opencode run --server`; the server takes messages mid-turn (steer).

When a session moves to a model with a smaller window than its context needs,
OpenCode would compact it with that smaller model, which sees only a shortened
history. Before such a turn Tokenia has the session's previous, larger model
compact it instead, through OpenCode's own API on a private server.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import signal
import socket
import string
from pathlib import Path
from typing import Any, Callable

import httpx

from .base import (Exchanges, Outcome, Parser, RunSpec, Usage, Vendor, activity, epoch, output, tool_step,
                   write_private)

log = logging.getLogger("tokenia.opencode")

# Fixed: no update checks, no model lists from the internet, none of Claude Code's files.
ENVIRONMENT = {
    "OPENCODE_DISABLE_AUTOUPDATE": "1",
    "OPENCODE_DISABLE_MODELS_FETCH": "1",
    "OPENCODE_DISABLE_FREE_MODELS": "1",
    "OPENCODE_DISABLE_CLAUDE_CODE_PROMPT": "1",
    "OPENCODE_DISABLE_CLAUDE_CODE_SKILLS": "1",
}
MCP_HINT = "Tools from MCP servers are not listed one by one: reach them through the execute tool."


def merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in extra.items():
        out[key] = merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def write_or_remove(path: Path, text: str | None) -> list[str]:
    if text:
        write_private(path, text.strip() + "\n")
        return [str(path)]
    path.unlink(missing_ok=True)
    return []


def token_usage(tokens: dict[str, Any] | None) -> Usage:
    """OpenCode's token counts (a step's or a compaction's) as Tokenia's usage."""
    tokens = tokens or {}
    cache = tokens.get("cache") or {}
    return Usage(
        input_tokens=int(tokens.get("input") or 0) + int(cache.get("read") or 0) + int(cache.get("write") or 0),
        output_tokens=int(tokens.get("output") or 0),
        cached_tokens=int(cache.get("read") or 0),
        reasoning_tokens=int(tokens.get("reasoning") or 0),
    )


def last_context(messages: list[dict[str, Any]]) -> tuple[str, int] | None:
    """The model of the session's latest model call and how many tokens its context holds now;
    None if it was just compacted or has no model call yet. Each step is its own message."""
    for message in reversed(messages):
        if message.get("type") == "compaction" and message.get("status") == "completed":
            return None
        if message.get("type") == "assistant" and message.get("tokens"):
            usage = token_usage(message["tokens"])
            return str((message.get("model") or {}).get("id") or ""), usage.input_tokens + usage.output_tokens
    return None


async def stop(process: asyncio.subprocess.Process) -> None:
    if process.returncode is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
            await asyncio.wait_for(process.wait(), 10)
        except ProcessLookupError:
            pass
        except TimeoutError:
            os.killpg(process.pid, signal.SIGKILL)
            await process.wait()


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


# OpenCode's tools as activity (base.tool_step). It reports a tool once, when it has ended.
TOOLS = {
    "shell": ("command", "command"), "bash": ("command", "command"),
    "read": ("read", "filePath|path"), "grep": ("read", "pattern in path"), "glob": ("read", "pattern in path"),
    "list": ("read", "path"),
    "write": ("edit", "filePath|path"), "edit": ("edit", "filePath|path"), "patch": ("edit", "filePath|path"),
    "webfetch": ("web", "url"), "websearch": ("web", "query"),
    "task": ("subagent", "description|prompt"), "subagent": ("subagent", "description|prompt"),
}
QUIET_TOOLS = {"todoread"}


class OpenCodeParser(Parser):
    def __init__(self) -> None:
        super().__init__()
        self.stopped = False  # the agent's last step ended its reply

    @property
    def takes_input(self) -> bool:
        return not self.stopped

    def tool(self, part: dict[str, Any]) -> list[Any]:
        """A tool call (reported once it ended) as activity; its to-do list as a plan."""
        name, state = str(part.get("tool") or ""), part.get("state") or {}
        given = state.get("input") if isinstance(state.get("input"), dict) else {}
        if name in QUIET_TOOLS or not part.get("id"):
            return []
        if name == "todowrite":
            return [self.plan([{"text": str(t.get("content") or ""), "status": str(t.get("status") or "pending")}
                               for t in given.get("todos") or [] if isinstance(t, dict)])]
        kind, summary = tool_step(TOOLS, name, given)
        code = ((state.get("metadata") or {}).get("metadata") or {}).get("exit")
        status = {"completed": "completed", "error": "failed"}.get(str(state.get("status")), "in_progress")
        if isinstance(code, int) and code != 0:
            status = "failed"
        return [activity(str(part["id"]), kind, summary, status)]

    def feed(self, event: dict[str, Any]) -> list[Any]:
        if isinstance(event.get("sessionID"), str):
            self.session_id = event["sessionID"]
        kind, part = event.get("type"), event.get("part") or {}
        # It takes messages until a step ends its reply; an error may not be the end (it goes on).
        if kind == "step_start":
            self.stopped = False
        elif kind == "step_finish":
            self.stopped = part.get("reason") == "stop"
        if kind == "tool_use":
            return self.tool(part)
        if kind == "text" and isinstance(part.get("text"), str) and part["text"]:
            out = self.message_break() + [part["text"]]
            self.wrote_text = True
            return out
        if kind == "step_finish":
            tokens = part.get("tokens") or {}
            usage = self.usage or Usage()
            step = token_usage(tokens)
            usage.add(step)
            self.usage = usage
            # Each step is one model call: its context, in a window the model table knows.
            self.context = {"tokens": step.input_tokens + step.output_tokens, "window": None}
            self.error = None  # the run went on after any earlier error: that one was not fatal
        elif kind == "error":
            error = event.get("error")
            message = error.get("message") if isinstance(error, dict) else error
            self.error = str(message or "OpenCode reported an error")
        return []


class OpenCode(Vendor):
    name = "opencode"
    keeps_home = True

    def prepare(self, spec: RunSpec, config: Any) -> dict[str, str]:
        home = Path(spec.home or "")
        for name in ("config/opencode", "data", "cache", "state"):
            (home / name).mkdir(parents=True, exist_ok=True)
        oc = config.opencode
        hint = MCP_HINT if spec.mcp_servers or "mcp" in oc.settings else ""
        base = "\n\n".join(t for t in (oc.instructions.strip(), hint) if t)
        files = write_or_remove(home / "tokenia.md", base) + write_or_remove(home / "instructions.md", spec.instructions)
        models = {}
        for model in config.models.values():
            if model.vendor != self.name:
                continue
            options = {**model.options, **(spec.options if model.model == spec.model else {})}
            models[model.model] = {
                "name": model.model,
                "limit": {"context": model.context_tokens, "output": model.output_tokens or 16384},
                "modalities": {"input": list(model.input), "output": ["text"]},
                **({"options": options} if options else {}),
            }
        settings = {
            "model": f"tokenia/{spec.model}",
            "enabled_providers": ["tokenia"],
            "autoupdate": False,
            "share": "disabled",
            "snapshot": False,
            # bwrap, not OpenCode, decides what the agent may change; a person at `tokenia open` is asked.
            "permission": "ask" if spec.interactive else "allow",
            "instructions": files,
            "provider": {"tokenia": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Tokenia",
                "options": {"baseURL": oc.base_url, "apiKey": "tokenia"},
                "models": models,
            }},
        }
        if spec.mcp_servers:
            settings["mcp"] = {
                name: {"type": "remote", "url": server["url"], "headers": server.get("headers") or {}, "enabled": True}
                for name, server in spec.mcp_servers.items()
            }
            if "search" in spec.mcp_servers:  # Tokenia's web_search takes the place of OpenCode's own
                settings["websearch"] = False
        settings = merge(settings, oc.settings)
        write_private(home / "config/opencode/opencode.json", json.dumps(settings, indent=1, ensure_ascii=False))
        return {**ENVIRONMENT, **self.folders(home), **oc.env}

    async def messages(self, spec: RunSpec, executable: str, env: dict[str, str]) -> list[dict[str, Any]]:
        """The session's messages as OpenCode records them (none before its first turn)."""
        code, out, err = await output([executable, "session", "export", "--standalone", spec.resume_id or ""],
                                      cwd=spec.workspace, env=env, timeout=self.command_timeout)
        try:
            found = json.loads(out[out.index("{"):]) if code == 0 and "{" in out else {}
        except json.JSONDecodeError:
            return []
        messages = found.get("messages") if isinstance(found, dict) else None
        return [m for m in messages if isinstance(m, dict)] if isinstance(messages, list) else []

    async def history(self, native: str, executable: str, workspace: str, home: Path | None) -> Exchanges:
        found = Exchanges()
        if home is None or not home.is_dir():
            return found
        spec = RunSpec(vendor=self.name, model="", effort=None, prompt="", workspace=workspace, scope=[],
                       instructions=None, extra_access="none", resume_id=native, timeout=self.command_timeout)
        for message in await self.messages(spec, executable, {**ENVIRONMENT, **self.folders(home)}):
            if message.get("type") == "user":
                found.user(str(message.get("text") or ""), epoch((message.get("time") or {}).get("created")))
            elif message.get("type") == "assistant":
                found.reply("".join(b.get("text") or "" for b in message.get("content") or []
                                    if isinstance(b, dict) and b.get("type") == "text"))
        return found

    async def before_turn(self, spec: RunSpec, executable: str, env: dict[str, str], config: Any) -> Usage | None:
        try:
            return await self.compact_if_needed(spec, executable, env, config)
        except Exception as exc:  # OpenCode still compacts on the new model when the turn starts
            log.warning("checking session %s before its turn failed: %s", spec.resume_id,
                        f"{type(exc).__name__}: {exc}"[:300])
            return None

    async def compact_if_needed(self, spec: RunSpec, executable: str, env: dict[str, str], config: Any) -> Usage | None:
        if not spec.resume_id or spec.interactive:
            return None
        windows = {m.model: m for m in config.models.values() if m.vendor == self.name and m.context_tokens}
        new = windows.get(spec.model)
        if new is None or all(m.context_tokens <= new.context_tokens for m in windows.values()):
            return None  # no model has a larger window to switch down from
        last = last_context(await self.messages(spec, executable, env))
        if last is None:
            return None
        previous = windows.get(last[0])
        reply = new.output_tokens or 16384
        if previous is None or previous.context_tokens <= new.context_tokens:
            return None
        if last[1] <= min(new.context_tokens - reply, new.context_tokens * 0.8):
            return None  # it fits: no summary yet, so nothing is lost
        try:
            return await self.compact(spec, executable, env, previous.model)
        except Exception as exc:  # OpenCode still compacts on the new model when the turn starts
            log.warning("compacting session %s on %s failed: %s", spec.resume_id, previous.model,
                        f"{type(exc).__name__}: {exc}"[:300])
            return None

    async def serve(self, spec: RunSpec, executable: str, env: dict[str, str]) -> tuple[Any, str, str]:
        """A private OpenCode server for the session, sandboxed as its turns are: (process, url, password)."""
        port, password = free_port(), secrets.token_urlsafe(24)
        argv = self.sandboxed(spec, [executable, "serve", "--hostname", "127.0.0.1", "--port", str(port)])
        process = await asyncio.create_subprocess_exec(
            *argv, cwd=spec.workspace, env={**os.environ, **env, "OPENCODE_SERVER_PASSWORD": password},
            stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )
        url = f"http://127.0.0.1:{port}"
        try:
            async with httpx.AsyncClient(auth=("opencode", password), timeout=5) as client:
                deadline = asyncio.get_running_loop().time() + self.command_timeout
                while asyncio.get_running_loop().time() < deadline:
                    if process.returncode is not None:
                        raise RuntimeError(f"opencode serve exited with {process.returncode}")
                    try:
                        (await client.get(f"{url}/api/session")).raise_for_status()
                        return process, url, password
                    except httpx.TransportError:
                        await asyncio.sleep(0.25)
                    except httpx.HTTPStatusError as exc:
                        raise RuntimeError(f"opencode serve answered {exc.response.status_code}") from None
            raise TimeoutError("opencode serve did not start")
        except BaseException:
            await stop(process)
            raise

    async def compact(self, spec: RunSpec, executable: str, env: dict[str, str], model: str) -> Usage:
        """Summarize the session's history with `model`, on a private OpenCode server (`opencode run`
        has no way to compact), sandboxed as the session's turns are."""
        session = spec.resume_id
        process, url, password = await self.serve(spec, executable, env)
        try:
            async with httpx.AsyncClient(base_url=f"{url}/api", auth=("opencode", password), timeout=30) as client:
                (await client.post(f"/session/{session}/model",
                                   json={"model": {"providerID": "tokenia", "id": model}})).raise_for_status()
                (await client.post(f"/session/{session}/compact", json={})).raise_for_status()
                deadline = asyncio.get_running_loop().time() + spec.timeout
                while (await client.get(f"/session/{session}/inbox")).json().get("data"):  # until it starts
                    if asyncio.get_running_loop().time() > deadline:
                        raise TimeoutError("the compaction did not start")
                    await asyncio.sleep(0.25)
                (await client.post(f"/experimental/session/{session}/wait", timeout=spec.timeout)).raise_for_status()
        finally:
            await stop(process)
        done = next((m for m in reversed(await self.messages(spec, executable, env)) if m.get("type") == "compaction"), None)
        if not done or done.get("status") != "completed" or (done.get("model") or {}).get("id") != model:
            raise RuntimeError("no compaction was recorded")
        return token_usage(done.get("tokens"))

    compacts = True
    opens_on_chat_model = True
    shows_activity = True
    tells_context = True
    steers = True

    async def open_turn(self, spec: RunSpec, executable: str, env: dict[str, str]) -> Any:
        # The turn runs on a private server (sandboxed), which takes messages mid-turn; `opencode
        # run` only follows it, so it runs outside the sandbox.
        process, url, password = await self.serve(spec, executable, env)
        spec.server = {"url": url, "password": password}
        env["OPENCODE_PASSWORD"] = password
        return process

    async def close_turn(self, spec: RunSpec, handle: Any, ended: bool) -> None:
        server, spec.server = spec.server, None
        if handle is None:
            return
        # Cancelled or timed out: stopping the server stops the agent. Otherwise:
        if ended and server and spec.resume_id and handle.returncode is None:
            # A message that came in just as the turn ended starts more work: let it finish, so
            # the conversation isn't cut off mid-step (its reply is in the session's history).
            try:
                async with httpx.AsyncClient(auth=("opencode", server["password"]), timeout=spec.timeout) as client:
                    await client.post(f"{server['url']}/api/experimental/session/{spec.resume_id}/wait")
            except httpx.HTTPError:
                pass
        await stop(handle)

    async def deliver(self, spec: RunSpec, process: asyncio.subprocess.Process, text: str,
                      session_id: str | None) -> None:
        server = spec.server or {}
        async with httpx.AsyncClient(auth=("opencode", server.get("password", "")), timeout=30) as client:
            answer = await client.post(f"{server.get('url')}/api/session/{session_id}/prompt",
                                       json={"text": text, "delivery": "steer"})
            if answer.status_code >= 400:
                raise RuntimeError(f"opencode serve answered {answer.status_code}")

    async def compact_session(self, spec: RunSpec, executable: str, env: dict[str, str],
                              on_delta: Callable[[Any], None]) -> Outcome:
        if not spec.resume_id:
            return Outcome(error="the session has no conversation to compact yet")
        try:
            usage = await asyncio.wait_for(self.compact(spec, executable, env, spec.model), spec.timeout + 30)
        except TimeoutError:
            return Outcome(error=f"the compaction exceeded the timeout of {spec.timeout:g} seconds", timed_out=True)
        except (OSError, RuntimeError, httpx.HTTPError) as exc:
            return Outcome(error=f"OpenCode could not compact the conversation: {f'{type(exc).__name__}: {exc}'[:300]}")
        usage.context = {"tokens": None, "window": None}  # OpenCode counts it again on the next turn
        return Outcome(session_id=spec.resume_id, usage=usage)

    async def create(self, workspace: str, executable: str, model: str | None) -> str:
        # OpenCode's own form; `--session <id>` starts the conversation under it on the first turn.
        letters = string.ascii_letters + string.digits
        return "ses_" + secrets.token_hex(6) + "".join(secrets.choice(letters) for _ in range(14))

    async def export(self, native: str, executable: str) -> str:
        """A conversation from your own OpenCode (its usual data folder), as OpenCode's export JSON."""
        code, out, err = await output([executable, "session", "export", "--standalone", native],
                                      cwd=str(Path.home()), env=ENVIRONMENT, timeout=self.command_timeout)
        if code != 0 or not out.lstrip().startswith("{"):
            raise LookupError(native)
        return out

    async def locate(self, native: str, executable: str) -> str:
        await self.export(native, executable)
        return ""  # the export doesn't record the folder: the session's workspace must be given

    async def adopt(self, native: str, executable: str, workspace: str, home: Path | None) -> None:
        # A copy: your own OpenCode keeps the original, and the two go their own ways.
        data = await self.export(native, executable)
        home = Path(home or "")
        for name in ("config/opencode", "data", "cache", "state"):
            (home / name).mkdir(parents=True, exist_ok=True)
        file = home / "import.json"
        write_private(file, data)
        try:
            code, out, err = await output(
                [executable, "session", "import", "--standalone", "--directory", workspace, str(file)],
                cwd=workspace, env={**ENVIRONMENT, **self.folders(home)}, timeout=self.command_timeout)
        finally:
            file.unlink(missing_ok=True)
        if code != 0:
            raise RuntimeError((err or out).strip()[-300:] or "opencode session import failed")

    @staticmethod
    def folders(home: Path) -> dict[str, str]:
        return {"XDG_CONFIG_HOME": str(home / "config"), "XDG_DATA_HOME": str(home / "data"),
                "XDG_CACHE_HOME": str(home / "cache"), "XDG_STATE_HOME": str(home / "state")}

    def interactive(self, spec: RunSpec, executable: str) -> list[str]:
        # The session's own folder (set by prepare), its model and settings; no sandbox: you approve.
        return [executable, "--standalone", "--session", spec.resume_id or ""]

    def command(self, spec: RunSpec, executable: str) -> list[str]:
        # The message comes on stdin; a set title spares OpenCode a model call to name the session.
        server = ["--server", spec.server["url"]] if spec.server else ["--standalone"]
        argv = [executable, "run", *server, "--format", "json", "-m", f"tokenia/{spec.model}"]
        # A session's id is chosen when it is made; `--session` starts the conversation under it.
        argv += ["--session", spec.resume_id, "--title", "tokenia"] if spec.resume_id else ["--title", "tokenia"]
        return argv if spec.server else self.sandboxed(spec, argv)

    @staticmethod
    def sandboxed(spec: RunSpec, argv: list[str]) -> list[str]:
        if spec.extra_access == "yolo" or not spec.sandbox:
            return argv
        sandbox = [spec.sandbox, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp"]
        for directory in dict.fromkeys([spec.home or "", spec.workspace, *spec.scope]):
            if directory:
                sandbox += ["--bind", directory, directory]
        return sandbox + ["--die-with-parent", "--chdir", spec.workspace, "--", *argv]

    def parser(self, spec: RunSpec) -> Parser:
        return OpenCodeParser()
