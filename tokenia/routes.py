"""Agent endpoints: headless chat completions, sessions, and responses."""

from __future__ import annotations

import asyncio
import contextlib
import re
import sqlite3
from pathlib import Path
from typing import Annotated, Any, AsyncIterator, Literal

from fastapi import APIRouter, Body, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from .agents import VENDORS, Snapshot
from .agents.base import NATIVE_ID
from .quota import VENDORS as QUOTA_VENDORS
from .errors import ApiError, bad_request, conflict, not_found
from .formats import chat_chunk, chat_usage, response_events, response_object, sse
from .runs import Run, join_instructions
from .services import proxy_chat, validated
from .store import now

router = APIRouter()

# Requests -------------------------------------------------------------------


class McpServer(BaseModel):
    """A streamable HTTP MCP server. Its headers are secrets: never shown or logged."""

    model_config = ConfigDict(extra="forbid")

    url: str = Field(pattern=r"^https?://", max_length=2048)
    headers: dict[str, str] = {}
    timeout: float | None = Field(default=None, gt=0, le=86400)  # seconds a tool call may take


class PermissionTool(BaseModel):
    """One of the session's MCP tools, asked what a person would be asked (Claude)."""

    model_config = ConfigDict(extra="forbid")

    server: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    tool: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,128}$")


# Names become part of tool names (mcp__<name>__<tool>) and config keys.
McpServers = dict[Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,64}$")], McpServer]
ToolNames = list[Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,64}$")]]


class AgentOptions(BaseModel):
    """Tokenia's agent fields; with the OpenAI SDK they go in ``extra_body``."""

    model_config = ConfigDict(extra="allow")  # ignore other OpenAI parameters

    workspace: str | None = None
    scope: list[str] = []
    instructions: str | None = None
    extra_access: Literal["none", "ro", "yolo"] = "none"
    timeout_seconds: float | None = Field(default=None, gt=0)
    chat_template_kwargs: dict[str, Any] | None = None  # OpenCode models: e.g. {"enable_thinking": false}
    mcp_servers: McpServers | None = None  # headless calls only; sessions keep their own
    tools: ToolNames | None = None  # headless calls only: mcp.toml's tool servers, in place of [attach]
    instruction_files: list[str] | None = None  # headless calls only; sessions keep their own
    priority: Literal["high", "normal", "low"] = "normal"  # which waiting run gets the next free slot

    def model_options(self) -> dict[str, Any]:
        return {"chat_template_kwargs": self.chat_template_kwargs} if self.chat_template_kwargs is not None else {}


class ChatRequest(AgentOptions):
    model: str
    messages: list[dict[str, Any]] = Field(min_length=1)
    stream: bool = False
    stream_options: dict[str, Any] | None = None


ORIGIN = r"^[^\x00-\x1f]{1,128}$"  # a caller's label for who started a turn: one line


class ResponseRequest(AgentOptions):
    model: str
    input: str | list[dict[str, Any]]
    conversation: str | dict[str, Any] | None = None
    background: bool = False
    stream: bool = False
    origin: str | None = Field(default=None, pattern=ORIGIN)  # who started it, for listeners


# A session's id: the CLI's own conversation id, after its vendor.
SESSION_ID = re.compile(rf"(claude|codex|cursor|opencode):({NATIVE_ID.pattern})")


class SessionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str | None = None  # an existing CLI conversation to take over, as <vendor>:<id>
    vendor: Literal["claude", "codex", "cursor", "opencode"] | None = None
    name: str | None = Field(default=None, min_length=1, max_length=128)
    workspace: str | None = None
    scope: list[str] = []
    instructions: str | None = None
    instruction_files: list[str] | None = None
    mcp_servers: McpServers | None = None
    tools: ToolNames | None = None
    permission_tool: PermissionTool | None = None


class SessionUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=128)
    workspace: str | None = None
    scope: list[str] | None = None
    instructions: str | None = None
    instruction_files: list[str] | None = None
    mcp_servers: McpServers | None = None
    tools: ToolNames | None = None
    permission_tool: PermissionTool | None = None


class CompactRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instructions: str | None = None  # what to keep (Claude)
    model: str | None = None  # the model that writes the summary: by default the session's last one
    background: bool = False
    timeout_seconds: float | None = Field(default=None, gt=0)
    priority: Literal["high", "normal", "low"] = "normal"
    origin: str | None = Field(default=None, pattern=ORIGIN)  # who started it, for listeners


# Helpers --------------------------------------------------------------------


def check_length(state: Any, text: str | None, param: str) -> None:
    """Instructions and messages mid-turn: at most agents.max_instructions characters."""
    limit = state.config.max_instructions
    if text is not None and len(text) > limit:
        raise bad_request(f"{param} is over {limit} characters", param)


def tokenia(request: Request) -> Any:
    return request.app.state.tokenia


def directory(value: str, param: str) -> str:
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise bad_request(f"{param} must be an absolute path (or start with ~)", param)
    path = path.resolve()
    if not path.is_dir():
        raise bad_request(f"{param} is not an existing directory: {path}", param)
    return str(path)


def instruction_files(values: list[str] | None) -> list[str]:
    """Existing files, absolute or from ~; kept as given (not resolved) so a link
    that is later pointed elsewhere is followed on the next turn."""
    paths = []
    for value in values or []:
        path = Path(value).expanduser()
        if not path.is_absolute():
            raise bad_request("instruction_files must be absolute paths (or start with ~)", "instruction_files")
        if not path.is_file():
            raise bad_request(f"instruction file {path} doesn't exist", "instruction_files")
        paths.append(str(path))
    return list(dict.fromkeys(paths))


def directories(values: list[str], param: str) -> list[str]:
    return list(dict.fromkeys(directory(value, param) for value in values))


def content_text(content: Any, param: str) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") in ("text", "input_text", "output_text"):
                parts.append(str(part.get("text") or ""))
            else:
                kind = part.get("type") if isinstance(part, dict) else type(part).__name__
                raise bad_request(f"{param}: agent models accept text only, not {kind}", param)
        return "\n".join(parts)
    raise bad_request(f"{param} must be a string or an array of text parts", param)


def messages_to_prompt(messages: list[dict[str, Any]], param: str) -> tuple[str | None, str]:
    """Split messages into (instructions, prompt). Agents get one prompt per run,
    so earlier turns are written out as a transcript."""

    system: list[str] = []
    turns: list[tuple[str, str]] = []
    for index, message in enumerate(messages):
        if message.get("type", "message") != "message":
            raise bad_request(f"{param}[{index}]: item type {message.get('type')!r} is not supported", param)
        role = message.get("role", "user")
        text = content_text(message.get("content"), f"{param}[{index}].content")
        if role in ("system", "developer"):
            system.append(text)
        elif role in ("user", "assistant", "tool"):
            turns.append((role, text))
        else:
            raise bad_request(f"{param}[{index}].role {role!r} is not supported", param)
    if not turns or turns[-1][0] != "user":
        raise bad_request(f"{param} must end with a user message", param)
    if len(turns) == 1:
        prompt = turns[0][1]
    else:
        transcript = "\n\n".join(f"[{role}]\n{text}" for role, text in turns)
        prompt = f"The conversation so far, oldest first:\n\n{transcript}\n\nReply to the last user message."
    if not turns[-1][1].strip():
        raise bad_request("the last user message is empty", param)
    return join_instructions(*system), prompt


def mcp_for(vendor: str, servers: dict[str, McpServer] | None) -> dict[str, Any]:
    """Plain MCP server settings, if the vendor's CLI can take them."""
    if not servers:
        return {}
    if not VENDORS[vendor].supports_mcp:
        raise bad_request(f"{vendor} can't be given MCP servers per session or call", "mcp_servers")
    return {name: server.model_dump() for name, server in servers.items()}


def tools_for(state: Any, vendor: str, names: list[str] | None) -> list[str] | None:
    """A session's or call's own choice of mcp.toml's tool servers (None: [attach] decides)."""
    if names is None:
        return None
    state.runs.hub.refresh()
    known = set(state.runs.hub.servers) | set(state.runs.hub.tools.servers)
    unknown = [n for n in names if n not in known]
    if unknown:
        raise bad_request(f"no tool server {', '.join(unknown)}; there are {', '.join(sorted(known)) or 'none'} "
                          "(GET /v1/tools)", "tools")
    if names and not VENDORS[vendor].supports_mcp:
        raise bad_request(f"{vendor} can't be given tool servers per session or call", "tools")
    return list(dict.fromkeys(names))


def mcp_public(servers: dict[str, Any]) -> dict[str, Any]:
    return {
        name: {"url": server["url"], "headers": {header: "…" for header in server.get("headers") or {}},
               **({"timeout": server["timeout"]} if server.get("timeout") else {})}
        for name, server in servers.items()
    }


def permission_for(vendor: str, tool: Any, servers: dict[str, Any]) -> dict[str, str] | None:
    """A session's permission tool: one of its own MCP servers' tools, for Claude sessions."""
    if tool is None:
        return None
    if not VENDORS[vendor].takes_permission_tool:
        raise bad_request(f"{vendor} can't ask a tool for approvals in Tokenia's turns; only Claude sessions take "
                          "permission_tool", "permission_tool")
    if tool.server not in servers:
        raise bad_request(f"permission_tool's server {tool.server!r} is not one of the session's mcp_servers",
                          "permission_tool")
    return {"server": tool.server, "tool": tool.tool}


def check_model(state: Any, model: str) -> None:
    if model in state.config.services:
        raise bad_request(f"{model!r} is not an agent; only agents run here (chat models: /v1/chat/completions)", "model")
    if model not in state.config.models:
        raise bad_request(f"unknown model {model!r}; GET /v1/models lists them", "model")


def live_object(run: Run) -> dict[str, Any]:
    out = response_object(
        id=run.id, model=run.model, status=run.status, created_at=run.created_at,
        background=run.background, session_id=run.session_id, text=run.text,
        usage=run.usage, error=run.error, parts=run.parts(), still_running=run.still_running,
        error_info=run.error_info,
    )
    if run.origin:
        out["origin"] = run.origin
    if run.inbox.lost:  # messages sent in (POST …/input) that never reached the agent: the last ones sent
        out["undelivered_input"] = run.inbox.lost
    return out


def stored_object(row: dict[str, Any]) -> dict[str, Any]:
    return response_object(
        id=row["id"], model=row["model"], status=row["status"], created_at=row["created_at"],
        background=row["background"], session_id=row["session_id"], text=row["output_text"],
        usage=row["usage"], error=row["error"], error_info=row.get("error_info"),
    )


async def wait_unless_disconnected(request: Request, state: Any, run: Run) -> None:
    """Wait for a run; if the client goes away first, cancel it."""
    while not run.finished:
        try:
            await asyncio.wait_for(run.wait(), 1)
        except TimeoutError:
            if await request.is_disconnected():
                state.runs.cancel(run.id)
                await run.wait()


def event_stream(body: AsyncIterator[bytes]) -> StreamingResponse:
    return StreamingResponse(body, media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


def agent_failure(run: Run) -> ApiError:
    if run.timed_out:
        return ApiError(504, run.error or "agent timed out", "timeout_error")
    if run.status == "cancelled":
        return ApiError(499, "cancelled", "cancelled")
    if run.error_info and run.error_info["code"] == "usage_limited":
        return ApiError(429, run.error or "usage limit reached", "rate_limit_error", code="usage_limited",
                        extra={k: v for k, v in run.error_info.items() if k != "code"})
    return ApiError(502, run.error or "agent failed", "agent_error")


# Chat Completions (headless) --------------------------------------------------


@router.post("/v1/chat/completions")
async def chat_completions(request: Request, raw: dict[str, Any] = Body(...)) -> Any:
    state = tokenia(request)
    svc = state.config.services.get(raw.get("model")) if isinstance(raw.get("model"), str) else None
    if svc is not None and svc.type == "chat":
        return await proxy_chat(request, svc, raw)
    body: ChatRequest = validated(ChatRequest, raw)
    check_model(state, body.model)
    check_length(state, body.instructions, "instructions")
    system, prompt = messages_to_prompt(body.messages, "messages")
    run = state.runs.start(
        model_id=body.model,
        prompt=prompt,
        instructions=join_instructions(system, body.instructions),
        extra_access=body.extra_access,
        timeout=body.timeout_seconds,
        background=False,
        workspace=directory(body.workspace, "workspace") if body.workspace else None,
        scope=directories(body.scope, "scope"),
        options=body.model_options(),
        mcp_servers=mcp_for(state.config.models[body.model].vendor, body.mcp_servers),
        tools=tools_for(state, state.config.models[body.model].vendor, body.tools),
        instruction_files=instruction_files(body.instruction_files),
        priority=body.priority,
    )
    chat_id = "chatcmpl-" + run.id.removeprefix("resp_")

    if body.stream:
        include_usage = bool((body.stream_options or {}).get("include_usage"))

        async def stream() -> AsyncIterator[bytes]:
            try:
                yield sse(chat_chunk(chat_id, run.created_at, body.model, {"role": "assistant", "content": ""}))
                async for delta in run.follow():
                    if not isinstance(delta, str):
                        continue  # activity: not part of a Chat Completions stream
                    yield sse(chat_chunk(chat_id, run.created_at, body.model, {"content": delta}))
                if run.status == "completed":
                    yield sse(chat_chunk(chat_id, run.created_at, body.model, {}, "stop"))
                else:
                    yield sse(agent_failure(run).body())
                if include_usage:
                    usage_chunk = chat_chunk(chat_id, run.created_at, body.model, {})
                    usage_chunk.update(choices=[], usage=chat_usage(run.usage))
                    yield sse(usage_chunk)
                yield sse("[DONE]")
            finally:
                if not run.finished:  # the client went away
                    state.runs.cancel(run.id)

        return event_stream(stream())

    await wait_unless_disconnected(request, state, run)
    if run.status != "completed":
        raise agent_failure(run)
    return {
        "id": chat_id,
        "object": "chat.completion",
        "created": run.created_at,
        "model": body.model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": run.text}, "finish_reason": "stop"}],
        "usage": chat_usage(run.usage),
    }


# Sessions ---------------------------------------------------------------------


def session_public(state: Any, session: dict[str, Any], seen: Snapshot | None = None) -> dict[str, Any]:
    return {
        "id": session["id"],
        "object": "session",
        "name": session["name"],
        "vendor": session["vendor"],
        "workspace": session["workspace"],
        "scope": session["scope"],
        "instructions": session["instructions"],
        "instruction_files": session.get("instruction_files") or [],
        "mcp_servers": mcp_public(session.get("mcp_servers") or {}),
        "tools": session.get("tools"),  # null: mcp.toml's [attach] decides
        "permission_tool": session.get("permission_tool"),
        "backend_session_id": session["backend_session_id"],
        "active_response": state.runs.busy.get(session["id"]),
        **open_in_terminal(state, session, seen),
        "shared": bool(session.get("shared")),
        **context_public(state, session),
        "created_at": session["created_at"],
        "updated_at": session["updated_at"],
    }


def context_public(state: Any, session: dict[str, Any]) -> dict[str, Any]:
    """How full the session's context was after its latest turn, as that turn's usage said."""
    last = state.store.last_context(session["id"])
    if last is None:
        return {}
    return {"context": {"used_tokens": last["tokens"], "window": last["window"], "model": last["model"],
                        "at": last["at"]}}


def open_in_terminal(state: Any, session: dict[str, Any], seen: Snapshot | None = None) -> dict[str, Any]:
    where = state.runs.terminal(session, seen)
    return {"open_in_terminal": where is not None, "terminal": where}


def find_session(state: Any, key: str) -> dict[str, Any]:
    session = state.store.get_session(key)
    if session is None:
        raise not_found(f"no session {key!r}")
    return session


def check_name_free(state: Any, name: str | None, own_id: str | None = None) -> None:
    if name == "events":
        raise bad_request("a session can't be named 'events' (GET /v1/sessions/events is the event stream)", "name")
    if name:
        existing = state.store.get_session(name)
        if existing and existing["id"] != own_id:
            raise conflict(f"a session named {name!r} already exists", "name_taken")


@router.post("/v1/sessions", status_code=201)
async def create_session(body: SessionCreate, request: Request) -> Any:
    state = tokenia(request)
    check_length(state, body.instructions, "instructions")
    check_name_free(state, body.name)
    vendor, native = body.vendor, None
    if body.id is not None:
        match = SESSION_ID.fullmatch(body.id)
        if not match:
            raise bad_request("id is <vendor>:<the CLI's conversation id>, e.g. claude:1389…", "id")
        if vendor and vendor != match[1]:
            raise bad_request(f"id is a {match[1]} conversation, not {vendor}", "vendor")
        vendor, native = match[1], match[2]
    if vendor is None:
        raise bad_request("vendor is required (or id, to take over a conversation)", "vendor")
    if body.workspace is None and native is None:
        raise bad_request("workspace is required", "workspace")
    session = await make_session(
        state, vendor, native, body.name, directory(body.workspace, "workspace") if body.workspace else None,
        body.scope, body.instructions, body.instruction_files, body.mcp_servers, body.permission_tool, body.tools)
    out = session_public(state, session)
    if native is not None:  # taken over from the CLI: where it left off
        last = await state.runs.history(session, 1)
        out["last_exchange"] = last[-1] if last else None  # None too if reading history is switched off
    return out


async def make_session(state: Any, vendor: str, native: str | None, name: str | None, workspace: str | None,
                       scope: list[str] | None = None, instructions: str | None = None,
                       files: list[str] | None = None, mcp_servers: Any = None,
                       permission_tool: Any = None, tools: list[str] | None = None) -> dict[str, Any]:
    """A new session on a new CLI conversation, or (with ``native``) on an existing one."""
    mcp = mcp_for(vendor, mcp_servers)
    chosen = tools_for(state, vendor, tools)
    permission = permission_for(vendor, permission_tool, mcp)
    paths = instruction_files(files)
    extra = directories(scope or [], "scope")
    shared = native is not None  # a conversation from the CLI: deleting the session leaves it there
    if native is None:
        assert workspace is not None
        native = await state.runs.new_conversation(vendor, workspace)
    else:
        existing = state.store.get_session(f"{vendor}:{native}")
        if existing:
            raise conflict(f"{vendor}:{native} is already session {existing['name'] or existing['id']}", "session_exists")
        workspace = await state.runs.adopt(vendor, native, workspace, f"{vendor}:{native}")
    stamp = now()
    session = {
        "id": f"{vendor}:{native}",
        "name": name,
        "vendor": vendor,
        "workspace": workspace,
        "scope": [d for d in extra if d != workspace],
        "instructions": instructions,
        "instruction_files": paths,
        "mcp_servers": mcp,
        "permission_tool": permission,
        "tools": chosen,
        "backend_session_id": native,
        "shared": shared,
        "created_at": stamp,
        "updated_at": stamp,
    }
    try:
        state.store.create_session(session)
    except sqlite3.IntegrityError:  # another request took the name or the conversation meanwhile
        if state.store.get_session(session["id"]) is not None:
            raise conflict(f"{session['id']} is already a session", "session_exists") from None
        with contextlib.suppress(ApiError):
            await state.runs.erase(session)  # the conversation just made for it (a CLI's own one stays)
        raise conflict(f"a session named {name!r} already exists", "name_taken") from None
    return session


@router.get("/v1/sessions")
async def list_sessions(request: Request) -> Any:
    state = tokenia(request)
    seen = Snapshot()
    return {"object": "list", "data": [session_public(state, s, seen) for s in state.store.list_sessions()]}


@router.get("/v1/sessions/events")
async def session_events(request: Request) -> Any:
    """Server-sent events: session.opened / session.released when a session is opened in a terminal
    or closed again; session.turn.started / .ended for every turn on a session (with its origin).
    On connecting, a session.opened for each session open now and a session.turn.started for each
    turn running now."""
    state = tokenia(request)
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    state.runs.listeners.add(queue)
    current = [{"type": "session.opened", "session": key, "terminal": where}
               for key, where in state.runs.terminals.items()]
    current += [{"type": "session.turn.started", "session": key, "response": run_id,
                 "origin": state.runs.runs[run_id].origin}
                for key, run_id in state.runs.busy.items() if run_id in state.runs.runs]

    async def stream() -> AsyncIterator[bytes]:
        try:
            for event in current:
                yield sse(event, event["type"])
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), 15)
                except TimeoutError:
                    yield b": keep-alive\n\n"
                    continue
                yield sse(event, event["type"])
        finally:
            state.runs.listeners.discard(queue)

    return event_stream(stream())


@router.get("/v1/sessions/{key}/history")
async def session_history(key: str, request: Request, limit: int = Query(default=1, ge=1, le=100)) -> Any:
    """The session's last exchanges, oldest first: what was typed and the agent's final reply
    (text only), read from the CLI's own files, so turns had in a terminal are there too."""
    state = tokenia(request)
    session = find_session(state, key)
    found = await state.runs.history(session, limit)
    if found is None:
        raise ApiError(501, f"reading {session['vendor']} history is switched off ({session['vendor']}.toml [internals] history)",
                       "invalid_request_error", code="history_unavailable")
    return {"object": "list", "session": session["id"], "data": found}


@router.post("/v1/sessions/{key}/compact")
async def compact_session(key: str, body: CompactRequest, request: Request) -> Any:
    """Compact the session's conversation now, as its CLI's own /compact does: a run of its own
    (busy, open-in-terminal and slot rules as for a turn), answered as a response."""
    state = tokenia(request)
    check_length(state, body.instructions, "instructions")
    session = find_session(state, key)
    vendor = session["vendor"]
    if not VENDORS[vendor].compacts:
        raise ApiError(501, f"{vendor} has no way to compact a conversation on request; it compacts on its own",
                       "invalid_request_error", code="compact_unsupported")
    if body.instructions and not VENDORS[vendor].compacts_with_instructions:
        raise bad_request(f"{vendor} takes no instructions for a compaction", "instructions")
    model = body.model or compact_model(state, session)
    check_model(state, model)
    run = state.runs.start(
        model_id=model, prompt=body.instructions or "", instructions=None, extra_access="none",
        timeout=body.timeout_seconds, background=body.background, session=session, priority=body.priority,
        compact=True, origin=body.origin,
    )
    if not body.background:
        await wait_unless_disconnected(request, state, run)
        if run.refused:
            raise conflict(run.error or "session is open in a terminal", "session_busy")
    return live_object(run)


def compact_model(state: Any, session: dict[str, Any]) -> str:
    """The session's latest model if it is still configured, else its CLI's first available one."""
    last = state.store.last_model(session["id"])
    models = state.config.models
    if last in models and models[last].vendor == session["vendor"]:
        return last
    for model in models.values():
        if model.vendor == session["vendor"] and model.id in state.registry.resolved:
            return model.id
    raise ApiError(503, f"no {session['vendor']} model is available to compact with", "server_error")


@router.get("/v1/sessions/{key}")
async def get_session(key: str, request: Request) -> Any:
    state = tokenia(request)
    return session_public(state, find_session(state, key))


@router.patch("/v1/sessions/{key}")
async def update_session(key: str, body: SessionUpdate, request: Request) -> Any:
    state = tokenia(request)
    check_length(state, body.instructions, "instructions")
    session = find_session(state, key)
    fields: dict[str, Any] = {}
    if "name" in body.model_fields_set:
        check_name_free(state, body.name, session["id"])
        fields["name"] = body.name
    if body.workspace is not None:
        fields["workspace"] = directory(body.workspace, "workspace")
    if body.scope is not None:
        workspace = fields.get("workspace", session["workspace"])
        fields["scope"] = [d for d in directories(body.scope, "scope") if d != workspace]
    if "instructions" in body.model_fields_set:
        fields["instructions"] = body.instructions
    if "instruction_files" in body.model_fields_set:  # replaces the list; null or [] removes them
        fields["instruction_files"] = instruction_files(body.instruction_files)
    if "mcp_servers" in body.model_fields_set:  # replaces the whole set; null or {} removes them
        fields["mcp_servers"] = mcp_for(session["vendor"], body.mcp_servers)
    if "tools" in body.model_fields_set:  # replaces the list; null goes back to [attach], [] is none
        fields["tools"] = tools_for(state, session["vendor"], body.tools)
    servers = fields.get("mcp_servers", session.get("mcp_servers") or {})
    if "permission_tool" in body.model_fields_set:  # null removes it
        fields["permission_tool"] = permission_for(session["vendor"], body.permission_tool, servers)
    elif session.get("permission_tool") and session["permission_tool"]["server"] not in servers:
        raise bad_request("these mcp_servers drop the permission tool's server: change or remove permission_tool too",
                          "mcp_servers")
    if fields:
        state.store.update_session(session["id"], **fields)
    return session_public(state, find_session(state, session["id"]))


@router.delete("/v1/sessions/{key}")
async def delete_session(key: str, request: Request) -> Any:
    state = tokenia(request)
    session = find_session(state, key)
    if session["id"] in state.runs.busy:
        raise conflict(f"session {session['id']} is busy; cancel {state.runs.busy[session['id']]} first", "session_busy")
    where = state.runs.terminal(session)
    if where is not None:
        raise conflict(f"session {session['id']} is open in a terminal ({where['cli']}, pid {where['pid']}); "
                       "close it first", "session_busy")
    await state.runs.erase(session)  # its conversation goes too, unless it is shared with the CLI
    state.store.delete_session(session["id"])
    return {"id": session["id"], "object": "session.deleted", "deleted": True}


class Hold(BaseModel):
    pid: int = Field(gt=1)


@router.post("/v1/sessions/{key}/hold")
async def hold_session(key: str, body: Hold, request: Request) -> Any:
    """`tokenia open` holds a session while you use it in the CLI: turns get 409 session_busy meanwhile."""
    state = tokenia(request)
    session = find_session(state, key)
    state.runs.hold(session["id"], body.pid)
    state.runs.watch()
    return session_public(state, session)


@router.delete("/v1/sessions/{key}/hold")
async def release_session(key: str, request: Request) -> Any:
    state = tokenia(request)
    session = find_session(state, key)
    state.runs.holds.pop(session["id"], None)
    state.runs.watch()
    return session_public(state, session)


# Quota --------------------------------------------------------------------------


@router.get("/v1/quota")
async def get_quotas(request: Request) -> Any:
    state = tokenia(request)
    entries = await asyncio.gather(*(state.quotas.get(vendor) for vendor in QUOTA_VENDORS))
    return {"object": "list", "data": [{"object": "quota", **entry} for entry in entries]}


@router.get("/v1/quota/{vendor}")
async def get_quota(vendor: str, request: Request) -> Any:
    if vendor not in QUOTA_VENDORS:
        reason = "its CLI does not report usage" if vendor in VENDORS else "no such vendor"
        raise not_found(f"no quota for {vendor!r}: {reason}; quotas: {', '.join(QUOTA_VENDORS)}")
    return {"object": "quota", **await tokenia(request).quotas.get(vendor)}


# Responses ----------------------------------------------------------------------


@router.post("/v1/responses")
async def create_response(body: ResponseRequest, request: Request) -> Any:
    state = tokenia(request)
    check_model(state, body.model)
    check_length(state, body.instructions, "instructions")
    session = None
    if body.conversation is not None:
        key = body.conversation if isinstance(body.conversation, str) else body.conversation.get("id")
        if not isinstance(key, str):
            raise bad_request("conversation must be a session id or {\"id\": ...}", "conversation")
        session = find_session(state, key)
        if (body.workspace or body.scope or body.mcp_servers is not None or body.instruction_files is not None
                or body.tools is not None):
            raise bad_request(
                "workspace, scope, mcp_servers, tools and instruction_files belong to the session;"
                " change them with PATCH /v1/sessions/{id}"
            )
    if isinstance(body.input, str):
        if not body.input.strip():
            raise bad_request("input is empty", "input")
        system, prompt = None, body.input
    else:
        system, prompt = messages_to_prompt(body.input, "input")
    run = state.runs.start(
        model_id=body.model,
        prompt=prompt,
        instructions=join_instructions(system, body.instructions),
        extra_access=body.extra_access,
        timeout=body.timeout_seconds,
        background=body.background,
        session=session,
        workspace=directory(body.workspace, "workspace") if body.workspace and session is None else None,
        scope=directories(body.scope, "scope") if session is None else None,
        options=body.model_options(),
        mcp_servers=mcp_for(state.config.models[body.model].vendor, body.mcp_servers) if session is None else None,
        tools=tools_for(state, state.config.models[body.model].vendor, body.tools) if session is None else None,
        instruction_files=instruction_files(body.instruction_files) if session is None else None,
        origin=body.origin,
        priority=body.priority,
    )
    if body.stream:

        async def stream() -> AsyncIterator[bytes]:
            try:
                async for event in response_events(lambda: live_object(run), run.follow()):
                    yield sse(event, event["type"])
            finally:
                if not run.background and not run.finished:
                    state.runs.cancel(run.id)

        return event_stream(stream())
    if not body.background:
        await wait_unless_disconnected(request, state, run)
        if run.refused:
            raise conflict(run.error or "session is open in a terminal", "session_busy")
    return live_object(run)


async def _once(text: str | None) -> AsyncIterator[str]:
    if text:
        yield text


@router.get("/v1/responses/{response_id}")
async def get_response(
    response_id: str, request: Request, stream: bool = False, starting_after: int | None = None
) -> Any:
    state = tokenia(request)
    run = state.runs.get(response_id)
    if run is not None:
        if not stream:
            return live_object(run)
        events = response_events(lambda: live_object(run), run.follow(), starting_after)
    else:
        row = state.store.get_response(response_id)
        if row is None:
            raise not_found(f"no response {response_id!r}")
        if not stream:
            return stored_object(row)
        events = response_events(lambda: stored_object(row), _once(row["output_text"]), starting_after)

    async def body() -> AsyncIterator[bytes]:
        async for event in events:
            yield sse(event, event["type"])

    return event_stream(body())


class TurnInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input: str = Field(min_length=1)


@router.post("/v1/responses/{response_id}/input")
async def response_input(response_id: str, body: TurnInput, request: Request) -> Any:
    """Send a message into a running turn (Claude, OpenCode): the agent takes it before its next
    model call and goes on, its work not stopped. 409 turn_ended once the turn is over."""
    if not body.input.strip():
        raise bad_request("input is empty", "input")
    check_length(tokenia(request), body.input, "input")
    run = await tokenia(request).runs.send_input(response_id, body.input)
    return {"object": "response.input", "response": run.id, "status": run.status}


@router.post("/v1/responses/{response_id}/cancel")
async def cancel_response(response_id: str, request: Request) -> Any:
    state = tokenia(request)
    run = state.runs.cancel(response_id)
    if run is not None:
        await run.wait()
        return live_object(run)
    row = state.store.get_response(response_id)
    if row is None:
        raise not_found(f"no response {response_id!r}")
    return stored_object(row)


@router.delete("/v1/responses/{response_id}")
async def delete_response(response_id: str, request: Request) -> Any:
    state = tokenia(request)
    run = state.runs.cancel(response_id)
    if run is not None:
        await run.wait()
        state.runs.runs.pop(response_id, None)
    if not state.store.delete_response(response_id) and run is None:
        raise not_found(f"no response {response_id!r}")
    return {"id": response_id, "object": "response.deleted", "deleted": True}
