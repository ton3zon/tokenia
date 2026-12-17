"""What every agent CLI adapter shares: the run spec, stream events, and the
subprocess runner that streams a CLI's JSON-lines output."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import signal
from dataclasses import dataclass, field
from pathlib import Path
from datetime import datetime
from typing import Any, Awaitable, Callable, Iterator

log = logging.getLogger("tokenia.agents")

EXTRA_ACCESS = ("none", "ro", "yolo")
# A CLI's own conversation id: never starting with "-", so it can't pass for an option on a command line.
NATIVE_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_-]{0,127}")


@dataclass
class RunSpec:
    vendor: str
    model: str  # the vendor's own model id or alias, already resolved
    effort: str | None
    prompt: str
    workspace: str
    scope: list[str]
    instructions: str | None
    extra_access: str
    resume_id: str | None
    timeout: float
    # The instructions the CLI's conversation already carries (sessions only).
    thread_instructions: str | None = None
    # The CLI's own data folder, for CLIs Tokenia configures per session (OpenCode).
    home: str | None = None
    # Request options for the model, such as chat_template_kwargs (OpenCode).
    options: dict[str, Any] = field(default_factory=dict)
    # A sandbox to run the CLI in, for CLIs without one of their own (OpenCode: bwrap).
    sandbox: str | None = None
    # MCP servers for this turn: name -> {"url": ..., "headers": {...}} (streamable HTTP).
    mcp_servers: dict[str, dict[str, Any]] = field(default_factory=dict)
    # A private folder (mode 700) for this turn's own files (instructions, MCP config), removed after it.
    private: str | None = None
    # A headless call: the CLI must keep no transcript of it (sessions need theirs to resume).
    ephemeral: bool = False
    # `tokenia open`: a person works in the CLI, so it asks before acting (OpenCode).
    interactive: bool = False
    # The workspace is a folder Tokenia made for this call, deleted after it.
    throwaway: bool = False
    # An MCP tool that answers the CLI's approval prompts and questions: {"server", "tool"} (Claude).
    permission_tool: dict[str, str] | None = None
    # Compact the conversation instead of a turn; the prompt holds what to focus on (Claude only).
    compact: bool = False
    # The turn's private CLI server, for CLIs that take messages mid-turn through one (OpenCode):
    # {"url", "password"}, set by Vendor.open_turn.
    server: dict[str, str] | None = None


class Inbox:
    """Messages for a running turn: each reaches the agent before its next model call, and the turn
    goes on with it. Until the CLI is up (the turn queued or starting) they wait, then go in, in
    order; once the turn has ended they are refused (they make a new turn). `lost` counts messages
    taken that never reached the agent (the turn failed first, or the CLI refused one at its end)."""

    def __init__(self) -> None:
        self.state = "waiting"  # then "open", then "closed"
        self.waiting: list[str] = []
        self.lost = 0
        self.deliver: Callable[[str], Awaitable[bool]] | None = None
        self.lock = asyncio.Lock()  # one delivery at a time, so messages keep their order

    async def send(self, text: str) -> str:
        """"held" (it goes in once the CLI is up), "sent", "closed" (the turn has ended) or
        "failed" (the CLI didn't take it)."""
        async with self.lock:
            if self.state == "waiting":
                self.waiting.append(text)
                return "held"
            if self.state == "open" and self.deliver is not None:
                return "sent" if await self.deliver(text) else "failed"
            return "closed"

    async def start(self, deliver: Callable[[str], Awaitable[bool]]) -> None:
        """The CLI is up and has the turn's message: deliver what waited, and from now on at once."""
        async with self.lock:
            if self.state != "waiting":
                return
            self.deliver, self.state = deliver, "open"
            waiting, self.waiting = self.waiting, []
            for text in waiting:
                if not await deliver(text):
                    self.lost += 1

    def close(self) -> None:
        if self.state != "closed":
            self.lost += len(self.waiting)  # the turn ended before the CLI could take them
            self.waiting = []
        self.state = "closed"


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    # How full the conversation's context is after the turn: {"tokens", "window"}, either None
    # when the CLI didn't say (tokens: just compacted, its new size unknown). None: not known at all.
    context: dict[str, int | None] | None = None

    def add(self, other: Usage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cached_tokens += other.cached_tokens
        self.reasoning_tokens += other.reasoning_tokens
        if other.context is not None:  # the later one is the context as it is now
            self.context = other.context

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.input_tokens + self.output_tokens,
            "input_tokens_details": {"cached_tokens": self.cached_tokens},
            "output_tokens_details": {"reasoning_tokens": self.reasoning_tokens},
        }
        if self.context is not None:
            out["context_tokens"] = self.context.get("tokens")
            out["context_window"] = self.context.get("window")
        return out


@dataclass
class Outcome:
    session_id: str | None = None
    usage: Usage | None = None
    error: str | None = None
    timed_out: bool = False
    still_running: list[dict[str, str]] = field(default_factory=list)
    # The plan's usage limit stopped the turn: {"window"?, "resets_at"?}, what the CLI said of it.
    limited: dict[str, Any] | None = None


# How the CLIs word a plan's usage limit: Claude ("Claude AI usage limit reached|<epoch>",
# "You've hit your limit · resets 3pm"), Codex ("You've hit your usage limit. … Try again at …").
LIMIT_TEXT = re.compile(r"usage limit|hit your (?:usage )?limit|usage_limit_reached", re.I)


def limit_from_text(error: str) -> dict[str, Any] | None:
    if not LIMIT_TEXT.search(error):
        return None
    stamp = re.search(r"\|(\d{10})\b", error)  # Claude's older form carries the reset time
    return {"resets_at": int(stamp[1])} if stamp else {}


# A turn's output is text deltas (str) and, between them, these (dicts):
# - agent activity: a step the agent takes (a command, an edit, a sub-agent, its plan), sent as
#   the whole item each time its state changes; one line each, live only, never stored;
# - PART: one reply ended and the agent may go on (Claude, after a background sub-agent or job).
PART: dict[str, Any] = {"type": "part"}
SUMMARY_LIMIT = 200


def one_line(text: Any) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= SUMMARY_LIMIT else text[: SUMMARY_LIMIT - 1] + "…"


def command_summary(command: Any) -> str:
    """A shell command on one line: a script's lines joined with "; "."""
    return "; ".join(line.strip() for line in str(command or "").splitlines() if line.strip())


def activity(key: str, kind: str, summary: Any, status: str = "in_progress", parent: str | None = None,
             steps: list[dict[str, str]] | None = None) -> dict[str, Any]:
    item: dict[str, Any] = {"type": "agent_activity", "id": f"act_{key}", "kind": kind, "summary": one_line(summary),
                            "status": status, "parent": f"act_{parent}" if parent else None}
    if steps is not None:
        item["steps"] = steps
    return item


# A CLI's tools as activity: tool name -> (kind, what the summary shows). What it shows is an
# argument's name, "a|b" for the first of them the call has, or "a in b" for both joined ("pattern
# in path"). A command's summary is the command on one line. Tools not in the table are "other".
ToolTable = dict[str, tuple[str, str]]


def tool_step(table: ToolTable, name: str, given: dict[str, Any]) -> tuple[str, str]:
    rule = table.get(name)
    if rule is None:
        return "other", name
    kind, show = rule
    if " in " in show:
        summary = " in ".join(str(given[key]) for key in show.split(" in ") if given.get(key))
    else:
        summary = next((str(given[key]) for key in show.split("|") if given.get(key)), "")
    if kind == "command":
        summary = command_summary(summary)
    return kind, summary or name


def ended(item: dict[str, Any], failed: bool = False) -> dict[str, Any]:
    return {**item, "status": "failed" if failed else "completed"}


class Parser:
    """Turns one CLI's JSON events into text deltas and activity, a session id, usage and errors."""

    def __init__(self) -> None:
        self.session_id: str | None = None
        self.usage: Usage | None = None
        self.error: str | None = None
        self.wrote_text = False
        # The CLI said the plan's usage limit is reached: {"window"?, "resets_at"?}.
        self.limit: dict[str, Any] | None = None
        # Background work the CLI started and hadn't seen end: task id -> {"kind", "summary"}.
        self.running: dict[str, dict[str, str]] = {}
        self.plans = 0
        # The context after the main agent's last model call: {"tokens", "window"} (see Usage).
        self.context: dict[str, int | None] | None = None
        self.outbox: list[str] = []  # lines for the CLI's stdin, written after each event (a protocol's requests)
        self.undelivered = 0  # messages sent in that the CLI refused (Codex: the turn had just ended)

    def feed(self, event: dict[str, Any]) -> list[Any]:  # pragma: no cover - abstract
        raise NotImplementedError

    @property
    def takes_input(self) -> bool:
        """The turn still runs and can take another message (Vendor.steers)."""
        return True

    @property
    def ready(self) -> bool:
        """The CLI has the turn's message and runs it: messages can go in now."""
        return True

    def given_input(self) -> None:
        """A message was just sent in: the agent will answer it before the turn ends."""

    def input_line(self, text: str) -> str | None:
        """A message as the line the CLI reads on stdin (Claude: a user message; Codex: turn/steer);
        None: Vendor.deliver sends it."""
        return None

    def plan(self, steps: list[dict[str, str]]) -> dict[str, Any]:
        """The agent's to-do list as it is now: an item of its own each time it changes."""
        self.plans += 1
        steps = [dict(step) for step in steps]  # a snapshot: later changes make a new item
        done = sum(step["status"] == "completed" for step in steps)
        current = next((step["text"] for step in steps if step["status"] == "in_progress"), None)
        summary = f"{done} of {len(steps)} done" + (f"; now: {current}" if current else "")
        return activity(f"plan_{self.plans}", "plan", summary, "completed", steps=steps)

    def message_break(self) -> list[str]:
        """Separator between two assistant messages of one turn."""
        return ["\n\n"] if self.wrote_text else []


def message_text(spec: RunSpec) -> str:
    """The turn's message, for CLIs whose instructions travel in it (Codex: a resumed thread can't
    replace its developer instructions; Cursor has no system-prompt option). Sent once, and again
    whenever they change."""
    instructions, before = spec.instructions or None, spec.thread_instructions or None
    if not spec.resume_id:
        before = None
    if instructions == before:
        return spec.prompt
    if before is None:
        return f"[Instructions]\n{instructions}\n\n[Request]\n{spec.prompt}"
    update = instructions or "None. Earlier instructions no longer apply."
    return f"[Updated instructions: these replace any earlier ones]\n{update}\n\n[Request]\n{spec.prompt}"


async def output(argv: list[str], cwd: str | None = None, env: dict[str, str] | None = None,
                 timeout: float = 120) -> tuple[int, str, str]:
    """Run a short CLI command: exit code, stdout, stderr."""
    process = await asyncio.create_subprocess_exec(
        *argv, cwd=cwd, env={**os.environ, **env} if env else None, stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, start_new_session=True,
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout)
    except BaseException:
        if process.returncode is None:
            os.killpg(process.pid, signal.SIGKILL)
            await process.wait()
        raise
    return process.returncode or 0, stdout.decode(errors="replace"), stderr.decode(errors="replace")


def read_locks(text: str | None = None) -> dict[tuple[str, int], int]:
    """File locks held now, from /proc/locks: (device, inode) -> the holder's pid. Reading them
    takes no lock, so it never gets in a CLI's way."""
    if text is None:
        try:
            text = Path("/proc/locks").read_text()
        except OSError:
            return {}
    held: dict[tuple[str, int], int] = {}
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 6 or fields[1] == "->":  # "->": a process waiting for the lock, not holding it
            continue
        try:
            major, minor, inode = fields[5].split(":")
            held.setdefault((f"{major}:{minor}", int(inode)), int(fields[4]))
        except ValueError:
            continue
    return held


class Snapshot:
    """What the machine shows now about CLIs in use (held locks, CLIs' own records), read once
    per check however many sessions it covers."""

    def __init__(self) -> None:
        self.found: dict[str, Any] = {}

    def get(self, key: str, read: Callable[[], Any]) -> Any:
        if key not in self.found:
            self.found[key] = read()
        return self.found[key]

    def holder(self, path: Path) -> int | None:
        """The pid holding a lock on a file, if any."""
        try:
            stat = path.stat()
        except OSError:
            return None
        device = f"{os.major(stat.st_dev):02x}:{os.minor(stat.st_dev):02x}"
        return self.get("locks", read_locks).get((device, stat.st_ino))


def epoch(value: Any) -> int | None:
    """Seconds since 1970 from an ISO time ("2026-12-14T06:24:48.833Z") or milliseconds."""
    if isinstance(value, (int, float)):
        return int(value / 1000) if value > 10**11 else int(value)
    if isinstance(value, str) and value:
        try:
            return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp())
        except ValueError:
            return None
    return None


REQUEST = "\n\n[Request]\n"


class Exchanges:
    """A conversation as its exchanges: what someone typed, and the agent's final reply to it (text
    only: no tool calls, tool output or thinking). Readers feed it messages in order."""

    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []
        self.part: Any = None

    def user(self, text: str, at: int | None) -> None:
        text = text.strip()
        # Tokenia's turns for Codex and Cursor carry the session's instructions before the message.
        if text.startswith(("[Instructions]\n", "[Updated instructions")) and REQUEST in text:
            text = text.split(REQUEST, 1)[1].strip()
        if text:
            self.items.append({"user": text, "assistant": None, "at": at})
            self.part = None

    def reply(self, text: str, part: Any = None) -> None:
        """A text the agent wrote: the last one before the next message is its final reply; texts
        sharing a `part` (one message written in pieces) are joined."""
        if not self.items or not text.strip():
            return
        item = self.items[-1]
        if part is not None and part == self.part and item["assistant"]:
            item["assistant"] += text
        else:
            item["assistant"] = text
        self.part = part

    def last(self, limit: int) -> list[dict[str, Any]]:
        return [{**item, "assistant": item["assistant"].strip() if item["assistant"] else item["assistant"]}
                for item in (self.items[-limit:] if limit > 0 else [])]


def json_lines(path: Path) -> Iterator[dict[str, Any]]:
    try:
        with path.open(errors="replace") as lines:
            for line in lines:
                try:
                    value = json.loads(line)
                except ValueError:
                    continue
                if isinstance(value, dict):
                    yield value
    except OSError:
        return


def process_command(pid: int) -> str:
    """A running process's command line ("" if it is gone)."""
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        return ""


def write_private(path: Path, text: str) -> None:
    """Write a file only this user can read (it may hold MCP headers)."""
    path.unlink(missing_ok=True)  # a new file gets mode 600 even if an old one was wider
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as file:
        file.write(text)


class Vendor:
    name: str = ""
    command_timeout: float = 120.0  # short CLI commands (agents.command_timeout_seconds)
    background_grace: float = 120.0  # agents.background_grace_seconds (Claude)

    switched_off: frozenset[str] = frozenset()  # <vendor>.toml [internals] set to false

    def configure(self, config: Any) -> None:
        """Take the settings that apply outside a turn (set once, when the app starts)."""
        self.command_timeout = config.command_timeout_seconds
        self.background_grace = config.background_grace_seconds
        self.switched_off = config.internals_off.get(self.name, frozenset())

    def uses(self, feature: str) -> bool:
        """False for a feature that rests on the CLI's private files and is switched off
        (config.INTERNALS): history, terminal, erase, context, import."""
        return feature not in self.switched_off
    keeps_home = False  # True: Tokenia gives each session a data folder (RunSpec.home)
    supports_mcp = True  # False: the CLI has no way to take MCP servers per run

    def prepare(self, spec: RunSpec, config: Any) -> dict[str, str]:
        """Write any files the CLI needs before a turn; returns extra environment."""
        return {}

    def command(self, spec: RunSpec, executable: str) -> list[str]:  # pragma: no cover - abstract
        raise NotImplementedError

    def stdin_text(self, spec: RunSpec) -> str:
        return spec.prompt

    async def before_turn(self, spec: RunSpec, executable: str, env: dict[str, str], config: Any) -> Usage | None:
        """Work on the session before a turn runs (OpenCode: compacting); returns the tokens it spent."""
        return None

    def forget(self, spec: RunSpec, session_id: str | None) -> None:
        """After an ephemeral run: remove what the CLI kept of it, if it has no option not to."""

    async def history(self, native: str, executable: str, workspace: str, home: Path | None) -> Exchanges:
        """The conversation's exchanges, read from the CLI's own files."""
        return Exchanges()

    def window(self, native: str, seen: Snapshot) -> int | None:
        """The pid of a CLI window someone has this conversation open in, if the CLI shows it."""
        return None

    compacts = False  # True: compact_session works
    shows_activity = False  # True: the stream carries the agent's steps (agent_activity items)
    tells_context = False  # True: a turn's usage has its context fill
    compacts_with_instructions = False  # True: a compaction takes what to keep (Claude's /compact <text>)
    takes_permission_tool = False  # True: an MCP tool can answer its approval prompts (Claude)
    opens_with_turn = False  # True: a new conversation needs a turn to exist (Codex): create() gets a model
    instructions_in_message = False  # True: instructions travel in the turn's message, not `tokenia open`'s CLI
    opens_on_chat_model = False  # True: `tokenia open` runs it on one of Tokenia's chat models (OpenCode)
    open_elsewhere: str | None = None  # what the CLI's error says when a window has the conversation (Codex)
    steers = False  # True: a running turn takes more messages (Parser.input_line, or deliver)
    stdin_open = False  # True: stdin stays open while the turn runs (messages, a protocol's requests)

    async def open_turn(self, spec: RunSpec, executable: str, env: dict[str, str]) -> Any:
        """Start what the turn needs to take messages mid-turn (OpenCode: its private server);
        returns what close_turn ends."""
        return None

    async def close_turn(self, spec: RunSpec, handle: Any, ended: bool) -> None:
        """End what open_turn started; `ended`: the turn ran to its end (not cancelled or timed out)."""

    async def deliver(self, spec: RunSpec, process: asyncio.subprocess.Process, text: str,
                      session_id: str | None) -> None:
        """Send a message into the running turn some other way than stdin (OpenCode: its server)."""
        raise NotImplementedError

    async def compact_session(self, spec: RunSpec, executable: str, env: dict[str, str],
                              on_delta: Callable[[Any], None]) -> Outcome:
        """Compact the conversation now, with spec.model: summarize its history to free its context."""
        raise NotImplementedError

    async def context(self, native: str) -> dict[str, int | None] | None:
        """The conversation's context after a turn, read from the CLI's files when its output
        doesn't tell (Codex)."""
        return None

    async def erase(self, native: str, executable: str) -> None:
        """Delete a conversation from the CLI's own folders (a session is deleted: its context goes too)."""

    async def create(self, workspace: str, executable: str, model: str | None) -> str:
        """A new conversation's id, fixed before its first turn (a session's id is built from it)."""
        raise NotImplementedError

    async def locate(self, native: str, executable: str) -> str:
        """An existing conversation of this CLI: the folder it ran in, or "" if it didn't record one.
        LookupError if there is no such conversation."""
        raise LookupError(native)

    async def adopt(self, native: str, executable: str, workspace: str, home: Path | None) -> None:
        """Make an existing conversation usable by a new session (OpenCode copies it into the session)."""

    def interactive(self, spec: RunSpec, executable: str) -> list[str]:
        """The command for a person to continue the session in the CLI itself (`tokenia open`)."""
        raise NotImplementedError

    def parser(self, spec: RunSpec) -> Parser:  # pragma: no cover - abstract
        raise NotImplementedError


def _kill(process: asyncio.subprocess.Process, sig: int) -> None:
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        pass


async def _terminate(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return
    _kill(process, signal.SIGTERM)
    try:
        await asyncio.wait_for(process.wait(), 5)
    except TimeoutError:
        _kill(process, signal.SIGKILL)
        await process.wait()


async def execute(
    vendor: Vendor,
    spec: RunSpec,
    executable: str,
    on_delta: Callable[[Any], None],
    env: dict[str, str] | None = None,
    inbox: Inbox | None = None,
) -> Outcome:
    """Run one CLI turn. Cancelling the calling task kills the whole process group. With an
    inbox, the turn takes more messages while it runs (if the CLI can)."""
    if inbox is None or not vendor.steers:
        return await _execute(vendor, spec, executable, on_delta, env, None)
    env = dict(env or {})
    try:
        handle = await vendor.open_turn(spec, executable, env)
    except Exception as exc:
        inbox.close()
        return Outcome(error=f"could not start {vendor.name}: {exc}")
    ended = False  # the turn ran to its end: not cancelled, not timed out
    try:
        outcome = await _execute(vendor, spec, executable, on_delta, env, inbox)
        ended = not outcome.timed_out
        return outcome
    finally:
        inbox.close()
        await vendor.close_turn(spec, handle, ended)


async def _execute(vendor: Vendor, spec: RunSpec, executable: str, on_delta: Callable[[Any], None],
                   env: dict[str, str] | None, inbox: Inbox | None) -> Outcome:
    argv = vendor.command(spec, executable)
    try:
        process = await asyncio.create_subprocess_exec(
            *argv,
            cwd=spec.workspace,
            env={**os.environ, **env} if env else None,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
            limit=64 * 1024 * 1024,
        )
    except OSError as exc:
        return Outcome(error=f"could not start {argv[0]}: {exc.strerror or exc}")

    parser = vendor.parser(spec)
    try:
        return await _follow(vendor, spec, process, parser, on_delta, inbox)
    finally:
        if spec.ephemeral and vendor.uses("erase"):
            native = parser.session_id
            vendor.forget(spec, native if native and NATIVE_ID.fullmatch(native) else None)


async def _follow(
    vendor: Vendor, spec: RunSpec, process: asyncio.subprocess.Process, parser: Parser, on_delta: Callable[[Any], None],
    inbox: Inbox | None = None,
) -> Outcome:
    stderr_tail = bytearray()
    assert process.stdin is not None
    stdin = process.stdin
    keep_stdin = vendor.stdin_open  # open while the turn runs: messages go in there

    async def feed_stdin() -> None:
        try:
            stdin.write(vendor.stdin_text(spec).encode())
            await stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            if not keep_stdin:
                stdin.close()

    async def deliver(text: str) -> bool:
        """Send a message in; False if the CLI didn't take it (never raises: it may run mid-stream)."""
        try:
            line = parser.input_line(text)
            if line is None:
                await vendor.deliver(spec, process, text, parser.session_id or spec.resume_id)
            elif stdin.is_closing():
                return False
            else:
                stdin.write(line.encode())
                await stdin.drain()
        except Exception as exc:  # a CLI that went away or refused it: the turn goes on without it
            log.warning("a message for a running %s turn was not delivered: %s", vendor.name, type(exc).__name__)
            return False
        parser.given_input()
        return True

    async def send_outbox() -> None:
        lines, parser.outbox = parser.outbox, []
        if lines and not stdin.is_closing():
            try:
                stdin.write("".join(lines).encode())
                await stdin.drain()
            except (BrokenPipeError, ConnectionResetError):
                pass

    def turn_state() -> None:
        """After each event: once the turn can take no more, stop taking messages; a CLI that
        reads them on stdin then gets its end, and exits."""
        if parser.takes_input:
            return
        if inbox is not None:
            inbox.close()
        if keep_stdin and not stdin.is_closing():
            stdin.close()


    async def read_stderr() -> None:
        assert process.stderr is not None
        while chunk := await process.stderr.read(65536):
            stderr_tail.extend(chunk)
            del stderr_tail[:-8192]

    async def read_stdout() -> None:
        assert process.stdout is not None
        async for line in process.stdout:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict):
                try:
                    pieces = list(parser.feed(event))
                except Exception as exc:  # an event of a shape this version doesn't know: skip it
                    log.warning("%s: skipped an event Tokenia couldn't read (%s)", vendor.name, type(exc).__name__)
                    continue
                for piece in pieces:
                    if piece:
                        on_delta(piece)
                await send_outbox()
                turn_state()
                if inbox is not None and inbox.state == "waiting" and parser.ready:  # the CLI runs the turn now
                    await inbox.start(deliver)

    async def watch() -> None:
        """The turn can also end with no event (a CLI that let a wait run out): look every few seconds."""
        while keep_stdin and not stdin.is_closing():
            await asyncio.sleep(5)
            turn_state()

    async def run() -> None:
        watcher = asyncio.create_task(watch())
        try:
            await asyncio.gather(feed_stdin(), read_stderr(), read_stdout())
        finally:
            watcher.cancel()
            if inbox is not None:
                inbox.close()
            if not stdin.is_closing():
                stdin.close()
        await process.wait()

    outcome = Outcome()
    try:
        await asyncio.wait_for(run(), spec.timeout)
    except TimeoutError:
        outcome.timed_out = True
        await asyncio.shield(_terminate(process))
    except BaseException:  # cancelled, or an error here: the CLI and what it started never outlive the turn
        await asyncio.shield(_terminate(process))  # a second cancel can't cut it short of SIGKILL
        raise
    # The CLI's id for its conversation, used in paths and command lines: only a plain one.
    outcome.session_id = parser.session_id if parser.session_id and NATIVE_ID.fullmatch(parser.session_id) else None
    outcome.usage = parser.usage
    if parser.context is not None:
        outcome.usage = outcome.usage or Usage()
        outcome.usage.context = parser.context
    outcome.still_running = list(parser.running.values())
    if inbox is not None:
        inbox.lost += parser.undelivered
    if outcome.timed_out:
        outcome.error = f"agent exceeded the timeout of {spec.timeout:g} seconds"
    elif parser.error:
        outcome.error = parser.error
    elif process.returncode != 0:
        detail = stderr_tail.decode(errors="replace").strip()
        outcome.error = detail[-2000:] or f"agent exited with code {process.returncode}"
    if outcome.error and not outcome.timed_out:
        found = limit_from_text(outcome.error)
        if parser.limit is not None or found is not None:
            outcome.limited = {**(found or {}), **(parser.limit or {})}
    return outcome
