"""Running agent turns: one asyncio task per turn, its live text, and its record."""

from __future__ import annotations

import asyncio
import heapq
import itertools
import logging
import os
import secrets
import shutil
import time
from pathlib import Path
from typing import Any, AsyncIterator

from .agents import VENDORS, Inbox, RunSpec, Snapshot, Usage, execute
from .agents.models import ModelRegistry
from .config import Config
from .errors import ApiError, bad_request, conflict, crash_report
from .quota import VENDORS as QUOTA_VENDORS
from .store import Store, now

log = logging.getLogger("tokenia.runs")

TERMINAL = ("completed", "failed", "cancelled")


class TurnError(Exception):
    """A turn that can't start; the message becomes the response's error."""


def read_instruction_files(paths: list[str], limit: int) -> list[str]:
    texts = []
    for path in paths:
        try:
            text = Path(path).read_text(errors="replace")
        except OSError as exc:
            raise TurnError(f"instruction file {path} can't be read: {exc.strerror or exc}") from None
        if len(text) > limit:
            raise TurnError(f"instruction file {path} is over {limit} characters")
        texts.append(text)
    return texts


class Run:
    def __init__(self, run_id: str, model: str, session_id: str | None, background: bool):
        self.id = run_id
        self.model = model
        self.session_id = session_id
        self.background = background
        self.created_at = now()
        self.status = "queued"
        self.deltas: list[Any] = []  # text (str), and activity and reply ends (dicts): see agents.base
        self.still_running: list[dict[str, str]] = []  # background work the CLI left running
        self.usage: dict[str, Any] | None = None
        self.refused = False  # the CLI refused the turn: the session was open in a terminal
        self.error_info: dict[str, Any] | None = None  # {"code", …}: a failure callers act on
        self.error: str | None = None
        self.timed_out = False
        self.task: asyncio.Task[None] | None = None
        self.tool_token: str | None = None  # how the built-in tool groups know this run (mcp.toml)
        self.origin: str | None = None  # who started it, as its caller labelled it (e.g. telegram:alice)
        self.inbox = Inbox()  # messages sent in while it runs (POST /v1/responses/{id}/input)
        self._tick = asyncio.Event()

    @property
    def finished(self) -> bool:
        return self.status in TERMINAL

    @property
    def text(self) -> str:
        return "".join(d for d in self.deltas if isinstance(d, str))

    def parts(self) -> list[str]:
        """The reply split where the agent ended one and went on (Claude, after background work)."""
        parts, current = [], []
        for delta in self.deltas:
            if isinstance(delta, str):
                current.append(delta)
            elif delta.get("type") == "part":
                parts.append("".join(current))
                current = []
        parts.append("".join(current))
        return [part.strip() for part in parts if part.strip()]

    def notify(self) -> None:
        self._tick.set()
        self._tick = asyncio.Event()

    def add(self, piece: Any) -> None:
        self.deltas.append(piece)
        self.notify()

    async def wait(self) -> None:
        while not self.finished:
            await self._tick.wait()

    async def follow(self, start: int = 0) -> AsyncIterator[Any]:
        """Yield deltas (text and activity) from index ``start`` until the run finishes."""
        index = start
        while True:
            while index < len(self.deltas):
                yield self.deltas[index]
                index += 1
            if self.finished:
                return
            await self._tick.wait()


PRIORITIES = ("high", "normal", "low")


class Slots:
    """Run slots handed out by priority, then first come first served."""

    def __init__(self, count: int):
        self.free = count
        self.waiting: list[tuple[int, int, asyncio.Future[None]]] = []
        self.order = itertools.count()

    async def acquire(self, priority: str) -> None:
        if self.free > 0 and not self.waiting:
            self.free -= 1
            return
        future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        heapq.heappush(self.waiting, (PRIORITIES.index(priority), next(self.order), future))
        try:
            await future
        except asyncio.CancelledError:
            if future.done() and not future.cancelled():
                self.release()  # the slot came just as the run was cancelled: pass it on
            raise  # a cancelled waiter stays in the heap; release() skips it

    def release(self) -> None:
        while self.waiting:
            _, _, future = heapq.heappop(self.waiting)
            if not future.done():
                future.set_result(None)
                return
        self.free += 1


def join_instructions(*parts: str | None) -> str | None:
    text = "\n\n".join(part.strip() for part in parts if part and part.strip())
    return text or None


class RunManager:
    def __init__(self, config: Config, store: Store, registry: ModelRegistry):
        self.config = config
        self.store = store
        self.registry = registry
        self.runs: dict[str, Run] = {}
        self.busy: dict[str, str] = {}  # session id -> running response id
        self.holds: dict[str, int] = {}  # session id -> pid of the `tokenia open` using it in a terminal
        self.slots = Slots(config.max_concurrent_runs)
        self.terminals: dict[str, dict[str, Any]] = {}  # session id -> where it is open, as last seen
        self.listeners: set[asyncio.Queue[dict[str, Any]]] = set()  # GET /v1/sessions/events
        self.quotas: Any = None  # set by the app: to complete a usage limit's details
        self.hub: Any = None  # set by the app: the built-in tool groups, which know each run's workspace

    def held(self, session_id: str) -> int | None:
        """The pid of a `tokenia open` holding the session, if it is still running."""
        pid = self.holds.get(session_id)
        if pid is not None:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                self.holds.pop(session_id, None)
                return None
            except PermissionError:
                pass
        return pid

    def terminal(self, session: dict[str, Any], seen: Snapshot | None = None) -> dict[str, Any] | None:
        """Where the session is open in a terminal, if it is: `tokenia open`, or its CLI run by hand
        (Claude's record of running CLIs, Codex's and Cursor's locks on the conversation)."""
        pid = self.held(session["id"])
        if pid is not None:
            return {"cli": "tokenia open", "pid": pid}
        native = session.get("backend_session_id")
        vendor = VENDORS[session["vendor"]]
        # A turn of ours holds the CLI's locks itself; [internals] terminal off: never detected.
        if not native or session["id"] in self.busy or not vendor.uses("terminal"):
            return None
        pid = vendor.window(native, seen or Snapshot())
        return {"cli": session["vendor"], "pid": pid} if pid is not None else None

    async def history(self, session: dict[str, Any], limit: int) -> list[dict[str, Any]] | None:
        """The session's last exchanges (oldest first), read from its CLI's own files when asked:
        Tokenia keeps no copy. None if reading them is switched off ([internals] history)."""
        vendor = VENDORS[session["vendor"]]
        if not vendor.uses("history"):
            return None
        native = session.get("backend_session_id")
        if not native:
            return []
        home = self.home(session["id"]) if vendor.keeps_home else None
        try:
            found = await vendor.history(native, self.registry.executable(session["vendor"]), session["workspace"], home)
        except Exception as exc:  # never fail a caller over a file the CLI changed its mind about
            log.warning("reading %s's history failed: %s", session["id"], type(exc).__name__)
            return []
        return found.last(limit)

    async def limited(self, vendor: str, said: dict[str, Any]) -> dict[str, Any]:
        """A usage limit as an error's details: what the CLI said, completed from its quota when it
        didn't say which window or when it resets (Codex only says it in words)."""
        info = {"code": "usage_limited", "vendor": vendor, **said}
        if ("window" not in info or "resets_at" not in info) and self.quotas and vendor in QUOTA_VENDORS:
            try:
                quota = await self.quotas.get(vendor, fresh=True)
            except Exception:  # what the CLI said is enough
                quota = {}
            full = [w for w in quota.get("windows") or [] if w.get("used_pct", 0) >= 100 and w.get("resets_at")]
            if full:
                last = max(full, key=lambda w: w["resets_at"])  # the turn waits for the last one to reset
                seconds = last.get("window_seconds")
                info.setdefault("window", "weekly" if seconds and seconds >= 7 * 86400 else last["name"])
                info.setdefault("resets_at", last["resets_at"])
        return info

    def watch(self) -> None:
        """Note sessions opened or released in a terminal since the last look; tell listeners."""
        seen = Snapshot()
        now: dict[str, dict[str, Any]] = {}
        for session in self.store.list_sessions():
            where = self.terminals.get(session["id"]) if session["id"] in self.busy else self.terminal(session, seen)
            if where is not None:
                now[session["id"]] = where
        events = [{"type": "session.opened", "session": key, "terminal": where}
                  for key, where in now.items() if self.terminals.get(key) != where]
        events += [{"type": "session.released", "session": key} for key in self.terminals if key not in now]
        self.terminals = now
        for event in events:
            log.info("%s %s %s", event["type"], event["session"], (event.get("terminal") or {}).get("cli", ""))
            self.announce(event)

    def announce(self, event: dict[str, Any]) -> None:
        """Tell GET /v1/sessions/events listeners."""
        for queue in self.listeners:
            queue.put_nowait(event)

    def hold(self, session_id: str, pid: int) -> None:
        if session_id in self.busy:
            raise conflict(f"session {session_id} is busy with {self.busy[session_id]}", "session_busy")
        other = self.held(session_id)
        if other is not None and other != pid:
            raise conflict(f"session {session_id} is already open in a terminal (pid {other})", "session_busy")
        session = self.store.get_session(session_id)
        where = self.terminal(session) if session and other is None else None
        if where is not None:
            raise conflict(f"session {session_id} is already open in a terminal ({where['cli']}, pid {where['pid']})",
                           "session_busy")
        self.holds[session_id] = pid

    async def new_conversation(self, vendor: str, workspace: str) -> str:
        """Start the CLI conversation a new session is built on, and return its id."""
        model = None
        if VENDORS[vendor].opens_with_turn:  # a turn makes it (Codex): its fast model does it
            ids = sorted((m for m in self.config.models.values() if m.vendor == vendor and m.id in self.registry.resolved),
                         key=lambda m: not m.id.endswith("-flash"))
            if not ids:
                raise ApiError(503, f"no {vendor} model is available to start the conversation", "server_error")
            model = self.registry.resolved[ids[0].id]
        try:
            return await VENDORS[vendor].create(workspace, self.registry.executable(vendor), model)
        except (OSError, RuntimeError, TimeoutError) as exc:
            raise ApiError(502, f"{vendor} could not start a conversation: {exc}", "agent_error") from None

    async def adopt(self, vendor: str, native: str, workspace: str | None, session_id: str) -> str:
        """Check that a CLI conversation exists and make it the session's; returns its workspace."""
        executable = self.registry.executable(vendor)
        if not VENDORS[vendor].uses("import"):
            raise ApiError(501, f"importing {vendor} conversations is switched off ({vendor}.toml [internals] import)",
                           "invalid_request_error", code="import_unavailable")
        try:
            recorded = await VENDORS[vendor].locate(native, executable)
        except LookupError:
            raise ApiError(404, f"no {vendor} conversation {native!r} on this machine", "invalid_request_error",
                           param="id") from None
        workspace = workspace or recorded
        if not workspace:
            raise bad_request(f"give the workspace: {vendor} doesn't record a conversation's folder", "workspace")
        if not Path(workspace).is_dir():
            raise bad_request(f"the conversation's folder {workspace} no longer exists: give a workspace", "workspace")
        home = self.home(session_id) if VENDORS[vendor].keeps_home else None
        try:
            await VENDORS[vendor].adopt(native, executable, workspace, home)
        except (OSError, RuntimeError, TimeoutError) as exc:
            self.forget(session_id)
            raise ApiError(502, f"{vendor} could not take over conversation {native}: {exc}", "agent_error") from None
        return workspace

    def get(self, run_id: str) -> Run | None:
        return self.runs.get(run_id)

    def start(
        self,
        *,
        model_id: str,
        prompt: str,
        instructions: str | None,
        extra_access: str,
        timeout: float | None,
        background: bool,
        session: dict[str, Any] | None = None,
        workspace: str | None = None,
        scope: list[str] | None = None,
        options: dict[str, Any] | None = None,
        mcp_servers: dict[str, Any] | None = None,
        tools: list[str] | None = None,
        origin: str | None = None,
        instruction_files: list[str] | None = None,
        priority: str = "normal",
        compact: bool = False,
    ) -> Run:
        model = self.config.models[model_id]
        resolved = self.registry.resolved.get(model_id)
        if resolved is None:
            problem = self.registry.problems.get(model_id, "not resolved yet")
            raise ApiError(503, f"model {model_id} is unavailable: {problem}", "server_error")
        if session is not None:
            if session["vendor"] != model.vendor:
                raise bad_request(
                    f"session {session['id']} belongs to {session['vendor']}; use a {session['vendor']} model", "model"
                )
            if session["id"] in self.busy:
                raise conflict(
                    f"session {session['id']} is busy with {self.busy[session['id']]}", "session_busy"
                )
            where = self.terminal(session)
            if where is not None:
                raise conflict(f"session {session['id']} is open in a terminal ({where['cli']}, pid {where['pid']}); "
                               "try again once it is closed", "session_busy")
        limit = self.config.agent_timeout_seconds
        if timeout is not None and timeout > limit:
            raise bad_request(f"timeout_seconds cannot exceed {limit:g}", "timeout_seconds")

        run_id = f"resp_{secrets.token_hex(12)}"
        temporary: Path | None = None
        if session is not None:
            workspace, scope = session["workspace"], session["scope"]
            instructions = join_instructions(session.get("instructions"), instructions)
            mcp_servers = session.get("mcp_servers")
            tools = session.get("tools")
            instruction_files = session.get("instruction_files")
        elif workspace is None:
            temporary = self.config.tmp_dir / run_id
            temporary.mkdir(parents=True, mode=0o700)
            workspace = str(temporary)
        home = None
        if VENDORS[model.vendor].keeps_home:
            home = self.home(session["id"]) if session else self.config.tmp_dir / f"{run_id}-home"
            home.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            home.mkdir(exist_ok=True, mode=0o700)
        private = None
        if home is None:  # for the turn's own files: instructions, MCP config (it holds headers)
            private = self.config.tmp_dir / f"{run_id}-private"
            private.mkdir(parents=True, mode=0o700)
        attached, tool_token = {}, None
        if self.hub is not None and VENDORS[model.vendor].supports_mcp:
            attached, tool_token = self.hub.attach(model_id, model.vendor, workspace, scope or [], tools)
        spec = RunSpec(
            vendor=model.vendor,
            model=resolved,
            effort=model.effort,
            prompt=prompt,
            workspace=workspace,
            scope=[d for d in (scope or []) if d != workspace],
            instructions=instructions,
            extra_access=extra_access,
            resume_id=session.get("backend_session_id") if session else None,
            timeout=timeout or limit,
            thread_instructions=session.get("thread_instructions") if session else None,
            home=str(home) if home else None,
            options=options or {},
            sandbox=self.config.opencode.sandbox or None,
            # mcp.toml's tool servers for this model, then the session's or call's own (same name: theirs)
            mcp_servers={**attached, **(mcp_servers or {})},
            permission_tool=session.get("permission_tool") if session else None,
            private=str(private) if private else None,
            ephemeral=session is None,
            throwaway=temporary is not None,
            compact=compact,
        )
        run = Run(run_id, model_id, session["id"] if session else None, background)
        run.tool_token = tool_token
        run.origin = origin
        if compact:
            run.inbox.close()  # a compaction takes no messages
        self.store.insert_response(
            {"id": run_id, "session_id": run.session_id, "model": model_id, "background": background,
             "status": run.status, "created_at": run.created_at}
        )
        self.runs[run_id] = run
        if session is not None:
            self.busy[session["id"]] = run_id
            self.announce({"type": "session.turn.started", "session": session["id"], "response": run_id,
                           "origin": origin})
        cleanup = [p for p in (temporary, None if session else home, private) if p is not None]
        run.task = asyncio.create_task(self._execute(run, spec, session, cleanup, instruction_files or [], priority))
        return run

    def home(self, session_id: str) -> Path:
        """A session's own CLI data folder (OpenCode's config and conversation)."""
        return self.config.root / "agents" / session_id.replace(":", "_")

    def forget(self, session_id: str) -> None:
        shutil.rmtree(self.home(session_id), ignore_errors=True)

    async def erase(self, session: dict[str, Any]) -> None:
        """Delete a session's conversation everywhere the CLI keeps it, and its own folder. A shared
        session (taken over from the CLI) keeps its conversation, as every session does when the CLI's
        [internals] erase is off: only Tokenia's folder (OpenCode's copy) goes."""
        native = session.get("backend_session_id")
        if native and not session.get("shared") and VENDORS[session["vendor"]].uses("erase"):
            try:
                await VENDORS[session["vendor"]].erase(native, self.registry.executable(session["vendor"]))
            except (OSError, RuntimeError, TimeoutError) as exc:
                raise ApiError(502, f"{session['vendor']} could not delete conversation {native}: {exc}; "
                               "the session is kept, so deleting can be tried again", "agent_error") from None
        self.forget(session["id"])

    async def _execute(
        self, run: Run, spec: RunSpec, session: dict[str, Any] | None, cleanup: list[Path], files: list[str],
        priority: str = "normal",
    ) -> None:
        started = time.monotonic()
        outcome = None
        try:
            await self.slots.acquire(priority)
            try:
                run.status = "in_progress"
                run.notify()
                self.store.update_response(run.id, status="in_progress")
                # Read when the turn starts, so every turn gets the files as they are now.
                spec.instructions = join_instructions(spec.instructions, *read_instruction_files(files, self.config.max_instructions))
                vendor = VENDORS[spec.vendor]
                env = vendor.prepare(spec, self.config)
                executable = self.registry.executable(spec.vendor)
                if spec.compact:
                    outcome = await vendor.compact_session(spec, executable, env, run.add)
                else:
                    spent = await vendor.before_turn(spec, executable, env, self.config)
                    outcome = await execute(vendor, spec, executable, run.add, env, run.inbox)
                    if spent is not None:  # the turn's tokens include the compaction before it
                        spent.add(outcome.usage or Usage())
                        outcome.usage = spent
            finally:
                self.slots.release()
            await self.fill_context(run, spec, outcome)
            run.error = outcome.error
            marker = VENDORS[spec.vendor].open_elsewhere
            if outcome.error and marker and marker in outcome.error and session is not None:
                # A window opened between our check and the turn: the CLI refused a second writer.
                run.refused = True
                run.error = f"session {session['id']} is open in a terminal ({spec.vendor}); try again once it is closed"
            run.timed_out = outcome.timed_out
            run.still_running = outcome.still_running
            if outcome.limited is not None:
                run.error_info = await self.limited(spec.vendor, outcome.limited)
                run.error = f"{spec.vendor}'s usage limit is reached" + (
                    f" until {time.strftime('%Y-%m-%d %H:%M %Z', time.localtime(run.error_info['resets_at']))}"
                    if run.error_info.get("resets_at") else "")
            run.status = "failed" if outcome.error else "completed"
            run.usage = outcome.usage.as_dict() if outcome.usage else None
        except asyncio.CancelledError:
            run.status, run.error = "cancelled", "cancelled by request"
        except TurnError as exc:
            run.status, run.error = "failed", str(exc)
        except Exception as exc:
            log.error("run %s crashed: %s", run.id, crash_report(exc))
            run.status, run.error = "failed", f"Tokenia internal error ({type(exc).__name__})"
        finally:
            run.inbox.close()  # messages still waiting (the turn ended before its CLI took them) count as lost
            self._finish(run, spec, session, outcome, started)
            if session is not None:
                self.announce({"type": "session.turn.ended", "session": session["id"], "response": run.id,
                               "origin": run.origin, "status": run.status})
            if self.hub is not None:
                self.hub.detach(run.tool_token)
            for path in cleanup:
                shutil.rmtree(path, ignore_errors=True)

    async def fill_context(self, run: Run, spec: RunSpec, outcome: Any) -> None:
        """Complete the turn's context: from the CLI's files when its output didn't say (Codex), the
        window from the model table or, for the same model, the session's last known one."""
        context = outcome.usage.context if outcome.usage else None
        native = (outcome.session_id or spec.resume_id) if run.session_id else None  # a headless call keeps no files
        if context is None and native and VENDORS[spec.vendor].uses("context"):
            try:
                context = await VENDORS[spec.vendor].context(native)
            except Exception as exc:  # a file the CLI changed: the context stays unknown
                log.warning("reading %s's context failed: %s", run.session_id, type(exc).__name__)
        if context is None:
            return
        context = dict(context)
        if context.get("window") is None:
            context["window"] = self.config.models[run.model].context_tokens
        if context.get("window") is None and run.session_id:
            last = self.store.last_context(run.session_id)
            if last and last["model"] == run.model:
                context["window"] = last["window"]
        outcome.usage = outcome.usage or Usage()
        outcome.usage.context = context

    def _finish(self, run: Run, spec: RunSpec, session: dict[str, Any] | None, outcome: Any, started: float) -> None:
        if session is not None:
            self.busy.pop(session["id"], None)
            new_id = outcome.session_id if outcome else None
            changes: dict[str, Any] = {}
            if new_id and new_id != session.get("backend_session_id"):
                changes["backend_session_id"] = new_id
            if run.status == "completed" and spec.compact:
                # The summary may have dropped instructions sent in a message (Codex): send them again.
                changes["thread_instructions"] = None
            elif run.status == "completed" and spec.instructions != session.get("thread_instructions"):
                changes["thread_instructions"] = spec.instructions
            if changes:
                self.store.update_session(session["id"], **changes)
        keep = run.background  # only background results are stored, until their TTL
        self.store.update_response(
            run.id,
            status=run.status,
            completed_at=now(),
            usage=run.usage,
            output_text=run.text if keep else None,
            error=run.error if keep else None,
            error_info=run.error_info,  # a code and times, never content: kept for every response
            expires_at=now() + self.config.result_ttl_seconds if keep else None,
        )
        usage = run.usage or {}
        log.info(
            "response %s model=%s session=%s access=%s status=%s seconds=%.1f tokens_in=%s tokens_out=%s",
            run.id, run.model, run.session_id or "-", spec.extra_access, run.status,
            time.monotonic() - started, usage.get("input_tokens", 0), usage.get("output_tokens", 0),
        )
        run.notify()
        asyncio.get_running_loop().call_later(self.config.live_seconds, self.runs.pop, run.id, None)

    async def send_input(self, run_id: str, text: str) -> Run:
        """A message into a running turn: the agent gets it before its next model call and goes on
        with it. Before the turn starts, it joins the turn's message."""
        run = self.runs.get(run_id)
        if run is None:
            raise ApiError(404, f"no running response {run_id}", "not_found_error")
        vendor = VENDORS[self.config.models[run.model].vendor]
        if not vendor.steers:
            raise ApiError(501, f"{vendor.name} can't take a message mid-turn: send it as the next turn",
                           "invalid_request_error", code="input_unsupported")
        result = "closed" if run.finished else await run.inbox.send(text)
        if result == "closed":
            raise conflict(f"response {run_id} has ended (or is ending): send the message as a new turn", "turn_ended")
        if result == "failed":
            raise ApiError(502, f"{vendor.name} didn't take the message; send it again, or as a new turn", "agent_error",
                           code="input_failed")
        log.info("response %s took a message mid-turn (%s)", run.id, result)
        return run

    def cancel(self, run_id: str) -> Run | None:
        run = self.runs.get(run_id)
        if run is not None and not run.finished and run.task is not None:
            run.task.cancel()
        return run

    async def shutdown(self) -> None:
        tasks = [run.task for run in self.runs.values() if run.task and not run.finished]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
