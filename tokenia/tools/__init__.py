"""Tokenia's own MCP tool servers, one per group at /mcp/<group> (streamable HTTP, stateless),
and the tool servers each agent run gets (``mcp.toml``).

An agent run reaches a built-in group with a header naming the run (``X-Tokenia-Run``), so the
tools know its workspace: files they make go there. Any other MCP client gets them inline."""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import secrets
from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from starlette.routing import Route
from starlette.types import Receive, Scope, Send

from ..config import BUILTIN_TOOLS, Config, ToolsConfig, load_tools, local_url

log = logging.getLogger("tokenia.tools")

RUN_HEADER = "X-Tokenia-Run"
# Seconds a CLI waits for one call to a built-in group: a local image, a long speech, or
# video_status waiting for a video take minutes (Codex's own default is 60).
BUILTIN_TIMEOUT = 600


class Hub:
    """What the built-in groups share: the config, an HTTP client for outside services, Tokenia's
    own API (in process, set by the app) and the running agent runs' workspaces."""

    def __init__(self, config: Config, http: httpx.AsyncClient):
        self.config = config
        self.http = http
        self.api: httpx.AsyncClient | None = None
        self.runs: dict[str, dict[str, Any]] = {}  # run token -> {"workspace": str, "scope": [str]}
        self.tools: ToolsConfig = config.tools  # mcp.toml as it stands now (see refresh)
        self.stamp = self._stamp()
        self.servers = build(self)

    def _stamp(self) -> tuple[int, int] | None:
        try:
            info = self.tools.path.stat() if self.tools.path else None
        except OSError:
            return None
        return (info.st_mtime_ns, info.st_size) if info else None

    def refresh(self) -> None:
        """Read mcp.toml again if it changed: your servers and [attach] take effect at once (for runs
        starting from now). Built-in groups are set up at start, so turning one on or off, or
        changing its settings, takes a restart. A file with a mistake is left unread (logged)."""
        stamp = self._stamp()
        if stamp == self.stamp or self.tools.path is None:
            return
        self.stamp = stamp
        try:
            new = load_tools(self.tools.path, _vendors(), set(self.config.models), self.config.services)
        except (ValueError, OSError) as exc:
            log.warning("mcp.toml not reloaded, the previous one stays: %s", exc)
            return
        kept = {name: getattr(self.tools, name) for name in BUILTIN_TOOLS}
        if any(getattr(new, name) != kept[name] for name in BUILTIN_TOOLS):
            log.warning("mcp.toml: changes to built-in groups take effect after `tokenia restart`")
        self.tools = dataclasses.replace(new, **kept)
        log.info("mcp.toml reloaded: %d servers of yours", len(self.tools.servers))

    def attach(self, model_id: str, vendor: str, workspace: str, scope: list[str],
               names: list[str] | None = None) -> tuple[dict[str, Any], str | None]:
        """The tool servers this run gets (``names``: the session's or call's own choice, else
        mcp.toml's [attach]), as MCP server settings, and the token its built-in groups know it by
        (to forget when it ends): built-in groups at Tokenia's own address (this machine, so no
        key), the user's servers as configured. A name no longer configured is left out."""
        self.refresh()
        found, token = {}, None
        chosen = self.tools.for_run(model_id, vendor) if names is None else names
        for name in chosen:
            if name not in self.tools.servers and name not in self.servers:
                continue
            if name in self.tools.servers:
                found[name] = dict(self.tools.servers[name])
                continue
            if token is None:
                token = secrets.token_urlsafe(24)
                self.runs[token] = {"workspace": workspace, "scope": list(scope)}
            found[name] = {"url": f"{local_url(self.config.host, self.config.port)}/mcp/{name}", "headers": {RUN_HEADER: token},
                           "timeout": BUILTIN_TIMEOUT}
        return found, token

    def detach(self, token: str | None) -> None:
        if token:
            self.runs.pop(token, None)


async def call(hub: Hub, path: str, method: str = "POST", **kwargs: Any) -> Any:
    """Tokenia's own API, in process; its errors become the tool's."""
    from mcp.server.fastmcp.exceptions import ToolError

    response = await hub.api.request(method, path, timeout=None, **kwargs)
    try:
        body = response.json()
    except ValueError:
        body = {}
    if response.status_code >= 400:
        message = (body.get("error") or {}).get("message") if isinstance(body, dict) else None
        raise ToolError(message or f"{path} failed ({response.status_code})")
    return body


def _vendors() -> set[str]:
    from ..agents import VENDORS

    return set(VENDORS)


def group_server(name: str, instructions: str) -> FastMCP:
    # Who may call is the Gatekeeper's job (networks and keys), so no host check here.
    return FastMCP(f"tokenia-{name}", instructions=instructions, stateless_http=True, json_response=True,
                   log_level="WARNING",
                   transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False))


def build(hub: Hub) -> dict[str, FastMCP]:
    """A server for every built-in group that is on."""
    tools, servers = hub.config.tools, {}
    if tools.search:
        from .search import create

        servers["search"] = create(tools.search, hub.http)
    if tools.image:
        from .image import create as create_image

        servers["image"] = create_image(tools.image, hub)
    if tools.video:
        from .video import create as create_video

        servers["video"] = create_video(tools.video, hub)
    if tools.audio:
        from .audio import create as create_audio

        servers["audio"] = create_audio(tools.audio, hub)
    if tools.vision:
        from .vision import create as create_vision

        servers["vision"] = create_vision(tools.vision, hub)
    return servers


class Endpoint:
    """One group's MCP endpoint, as a plain ASGI app."""

    def __init__(self, manager: StreamableHTTPSessionManager):
        self.manager = manager

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        await self.manager.handle_request(scope, receive, send)


def routes(servers: dict[str, FastMCP]) -> list[Route]:
    found = []
    for name, server in servers.items():
        server.streamable_http_app()  # makes its session manager
        endpoint = Endpoint(server.session_manager)
        found += [Route(f"/mcp/{name}", endpoint=endpoint, methods=["GET", "POST", "DELETE"]),
                  Route(f"/mcp/{name}/", endpoint=endpoint, methods=["GET", "POST", "DELETE"])]
    return found


@contextlib.asynccontextmanager
async def running(servers: dict[str, FastMCP]) -> Any:
    async with contextlib.AsyncExitStack() as stack:
        for server in servers.values():
            await stack.enter_async_context(server.session_manager.run())
        yield
