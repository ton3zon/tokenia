"""The FastAPI application: lifecycle, client filter, errors, service routes."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import ipaddress
import json
import logging
import os
import shutil
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, HTMLResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import manual, peers, tools
from .agents import VENDORS
from .agents.models import ModelRegistry
from .config import OPEN_PATHS, Config, ServiceModel
from .errors import ApiError, crash_report
from .routes import router
from .services import answer, renamed, router as services_router, send
from .quota import Quotas
from .runs import RunManager
from .store import Store

log = logging.getLogger("tokenia")
access = logging.getLogger("tokenia.access")


@dataclass
class Tokenia:
    config: Config
    store: Store
    registry: ModelRegistry
    runs: RunManager
    http: httpx.AsyncClient
    quotas: Quotas | None = None


class Gatekeeper:
    """Rejects clients outside the allowed networks, and callers other than this machine
    without a valid API key (except for the manual and /health); logs client, key name,
    method, path, status and time.

    Web pages are kept out: a browser on this machine is a keyless client, so a request a page
    on another site sends (it carries Origin or Sec-Fetch-Site) is refused, and so is one whose
    Host is a name Tokenia doesn't answer to (DNS rebinding).

    Query strings, bodies and keys are never logged."""

    def __init__(self, app: Any, config: Config):
        self.app = app
        self.config = config

    def needs_key(self, scope: dict[str, Any], host: str | None) -> bool:
        """Callers outside keyless_clients need a key; so do other accounts on this machine, unless
        keyless_other_users. Tokenia's own calls to itself (in-process, port 0) never do."""
        if self.config.needs_key(host):
            return True
        client = scope.get("client")
        if self.config.keyless_other_users or (client and client[1] == 0):
            return False
        uid = peers.owner(client, scope.get("server"))
        if uid is None:  # not a socket of this machine: a device in keyless_clients, unless it is loopback
            return loopback(host)
        return uid != os.getuid()

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        host = (scope.get("client") or (None,))[0]
        started = time.monotonic()
        headers = {name.decode("latin-1"): value.decode("latin-1") for name, value in scope.get("headers", [])}
        if "origin" not in headers and "sec-fetch-site" not in headers:
            # Every body Tokenia takes is JSON or multipart; curl -d labels JSON as a form.
            scope["headers"] = [(name, b"application/json" if name == b"content-type"
                                 and value.split(b";")[0].strip() == b"application/x-www-form-urlencoded" else value)
                                for name, value in scope.get("headers", [])]
        status = 0
        who = "-"

        async def tracked(message: dict[str, Any]) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        async def refuse(error: ApiError) -> None:
            headers = [(b"content-type", b"application/json")]
            if error.status == 401:
                headers.append((b"www-authenticate", b"Bearer"))
            await tracked({"type": "http.response.start", "status": error.status, "headers": headers})
            await send({"type": "http.response.body", "body": json.dumps(error.body()).encode()})

        try:
            if not self.config.client_allowed(host):
                await refuse(ApiError(403, "this client address is not allowed", "permission_error"))
            elif not self.config.host_allowed(headers.get("host", "")):
                await refuse(ApiError(403, f"Tokenia doesn't answer to the name {headers.get('host', '')!r}; "
                                      "add it to server.hostnames", "permission_error"))
            elif cross_site(headers):
                await refuse(ApiError(403, "requests from web pages of other sites are refused", "permission_error"))
            elif self.needs_key(scope, host) and scope["path"] not in OPEN_PATHS:
                key = api_key(scope)
                who = (self.config.key_name(key) if key else None) or "-"
                if who == "-":
                    message = ("invalid API key" if key else
                               "an API key is required: send Authorization: Bearer <key> (or X-Api-Key: <key>)")
                    await refuse(ApiError(401, message, "authentication_error", code="invalid_api_key"))
                else:
                    await self.app(scope, receive, tracked)
            else:
                await self.app(scope, receive, tracked)
        finally:
            access.info("%s %s %s %s %s %.0fms", host, who, scope["method"], scope["path"], status,
                        (time.monotonic() - started) * 1000)


def loopback(host: str | None) -> bool:
    try:
        address = ipaddress.ip_address(host or "")
    except ValueError:
        return False
    return address.is_loopback or bool(address.version == 6 and address.ipv4_mapped
                                       and address.ipv4_mapped.is_loopback)


def cross_site(headers: dict[str, str]) -> bool:
    """A request a web page on another site made: its Origin isn't this address, or the
    browser says so (another port on localhost counts as another site)."""

    if headers.get("sec-fetch-site", "same-origin") not in ("same-origin", "none"):
        return True
    origin = headers.get("origin")
    if origin is None:
        return False
    return origin.split("://", 1)[-1].rstrip("/").lower() != headers.get("host", "").lower()


def api_key(scope: dict[str, Any]) -> str | None:
    """The key from ``Authorization: Bearer <key>`` or ``X-Api-Key: <key>``."""

    for name, value in scope.get("headers", []):
        if name == b"authorization":
            scheme, _, token = value.decode("latin-1").partition(" ")
            if scheme.lower() == "bearer" and token.strip():
                return token.strip()
        elif name == b"x-api-key" and value.strip():
            return value.decode("latin-1").strip()
    return None


async def every(seconds: float, action: Any) -> None:
    while True:
        await asyncio.sleep(seconds)
        try:
            result = action()
            if asyncio.iscoroutine(result):
                await result
        except Exception as exc:
            log.error("periodic task failed: %s", crash_report(exc))


def create_app(config: Config, transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    tool_http = httpx.AsyncClient(transport=transport, follow_redirects=True)  # the services built-in tools call
    hub = tools.Hub(config, tool_http)
    tool_servers = hub.servers

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Tokenia clears folders of its own in its root (tmp/): never in a folder that isn't Tokenia's.
        if not config.db_path.exists() and config.root.is_dir():
            strangers = [p.name for p in config.root.iterdir() if p.name not in ("log", "tmp", "tokenia.lock")]
            if strangers:
                raise RuntimeError(f"storage.root {config.root} holds files that aren't Tokenia's ({strangers[0]}): "
                                   "give Tokenia a folder of its own")
        config.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        config.root.chmod(0o700)  # Tokenia's own: database, logs, sessions' folders
        for vendor in VENDORS.values():
            vendor.configure(config)
        # Runs' folders left by a crash (they may hold MCP headers); their runs are marked failed below.
        shutil.rmtree(config.tmp_dir, ignore_errors=True)
        config.tmp_dir.mkdir(mode=0o700)
        store = Store(config.db_path)
        store.mark_interrupted()
        purge = functools.partial(store.purge_expired, config.record_ttl_seconds)
        purge()
        registry = ModelRegistry(config)
        await registry.refresh()
        runs = RunManager(config, store, registry)
        runs.hub = hub
        http = httpx.AsyncClient(transport=transport, timeout=httpx.Timeout(600, connect=15), follow_redirects=True)
        quotas = Quotas(config)
        runs.quotas = quotas
        app.state.tokenia = Tokenia(config, store, registry, runs, http, quotas)
        tasks = [
            asyncio.create_task(every(config.model_refresh_seconds, registry.refresh)),
            asyncio.create_task(every(config.purge_seconds, purge)),
            asyncio.create_task(every(1, runs.watch)),  # sessions opened in a terminal (events)
            asyncio.create_task(every(2, hub.refresh)),  # mcp.toml edited: its servers and [attach] at once
        ]
        log.info("Tokenia ready on %s:%s", config.host, config.port)
        try:
            async with tools.running(tool_servers):
                yield
        finally:
            for task in tasks:
                task.cancel()
            await runs.shutdown()
            await http.aclose()
            await tool_http.aclose()
            await hub.api.aclose()

    app = FastAPI(title="Tokenia", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(Gatekeeper, config=config)

    @app.exception_handler(ApiError)
    async def api_error(_: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(exc.body(), status_code=exc.status)

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        where = ".".join(str(part) for part in first.get("loc", ())[1:]) or None
        message = f"{where}: {first.get('msg', 'invalid request')}" if where else first.get("msg", "invalid request")
        return JSONResponse(ApiError(400, message, param=where).body(), status_code=400)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        kind = "not_found_error" if exc.status_code == 404 else "invalid_request_error"
        message = "no such endpoint; see GET /help" if exc.status_code == 404 else str(exc.detail)
        return JSONResponse(ApiError(exc.status_code, message, kind).body(), status_code=exc.status_code)

    @app.exception_handler(Exception)
    async def crashed(_: Request, exc: Exception) -> JSONResponse:
        log.error("unhandled error: %s", crash_report(exc))
        return JSONResponse(ApiError(500, f"internal error ({type(exc).__name__})", "server_error").body(), status_code=500)

    def state(request: Request) -> Tokenia:
        return request.app.state.tokenia

    def local_services(t: Tokenia) -> list[ServiceModel]:
        """Models at model servers on this machine (providers with `local = true`)."""
        return [svc for svc in t.config.services.values() if svc.local]

    async def local_models(t: Tokenia) -> dict[str, dict[str, Any]]:
        """What the local model servers say about our models there (a quick look; nothing from one that is down)."""
        found: dict[str, dict[str, Any]] = {}
        by_url: dict[str, list[ServiceModel]] = {}
        for svc in local_services(t):
            by_url.setdefault(svc.base_url, []).append(svc)
        for url, services in by_url.items():
            try:
                listed = (await t.http.get(url + "/models", timeout=3)).json()["data"]
            except Exception:
                continue
            for svc in services:
                entry = next((m for m in listed if isinstance(m, dict) and m.get("id") == svc.model), None)
                if entry is not None:
                    found[svc.id] = renamed(entry, services)
        return found

    def service_status(svc: ServiceModel, local: dict[str, dict[str, Any]]) -> str:
        """A local server's model: the server's own status for it, else ready when the server lists it."""
        if not svc.local:
            return "ready"
        if svc.id not in local:
            return "unavailable"
        status = local[svc.id].get("status")
        return status if isinstance(status, str) and status else "ready"

    @app.get("/health")
    async def health(request: Request) -> Any:
        t = state(request)
        local = await local_models(t)
        return {
            "status": "ok",
            "models": {**{model_id: t.registry.status(model_id) for model_id in t.config.models},
                       **{svc.id: service_status(svc, local) for svc in t.config.services.values()}},
            "local": [svc.id for svc in local_services(t)],
            "running": sum(1 for run in t.runs.runs.values() if not run.finished),
        }

    async def model_request(request: Request) -> dict[str, Any]:
        raw = await request.body()
        if not raw.strip():
            return {}
        try:
            body = json.loads(raw)
        except ValueError:
            raise ApiError(400, "the body must be JSON") from None
        if not isinstance(body, dict):
            raise ApiError(400, "the body must be a JSON object")
        return body

    @app.post("/v1/models/load")
    async def load_model(request: Request) -> Any:
        body = await model_request(request)
        model_id = body.get("model")
        if not isinstance(model_id, str) or not model_id:
            raise ApiError(400, "model is required", param="model")
        return await local_model_call(request, "/models/load", body)

    @app.post("/v1/models/unload")
    async def unload_model(request: Request) -> Any:
        return await local_model_call(request, "/models/unload", await model_request(request))

    async def local_model_call(request: Request, path: str, body: dict[str, Any]) -> Any:
        """Loading and unloading happen at the local model server; a model of ours there goes by its
        name there, any other name (e.g. its prompt-expander) as it is."""
        services = local_services(state(request))
        if not services:
            raise ApiError(404, "no local models are configured", "not_found_error", param="model")
        model = body.get("model")
        svc = next((s for s in services if s.id == model), None)
        known = model in state(request).config.services or model in state(request).config.models
        if svc is None and model and (known or len({s.base_url for s in services}) > 1):
            raise ApiError(404, f"no local model {model!r}", "not_found_error", param="model")
        svc = svc or services[0]
        if model == svc.id:
            body = {**body, "model": svc.model}
        at_server = [s for s in services if s.base_url == svc.base_url]
        return renamed(answer(svc, await send(request, svc, "POST", path, json=body)), at_server)

    @app.get("/v1/models")
    async def models(request: Request) -> Any:
        t = state(request)
        data = []
        for model in t.config.models.values():
            entry = {
                "id": model.id, "object": "model", "created": 0, "owned_by": "tokenia",
                "type": "agent", "vendor": model.vendor,
                "model": t.registry.resolved.get(model.id), "configured": model.model,
                "effort": model.effort, "description": model.description,
                "status": t.registry.status(model.id),
                "compact": VENDORS[model.vendor].compacts,  # POST /v1/sessions/{id}/compact works
                "input": VENDORS[model.vendor].steers,  # POST /v1/responses/{id}/input works
                "activity": VENDORS[model.vendor].shows_activity,  # the stream shows the agent's steps
                "history": VENDORS[model.vendor].uses("history"),  # GET /v1/sessions/{id}/history works
                "tools": default_tools(t, model.id),  # mcp.toml's tool servers its runs get by default
            }
            if model.id in t.registry.problems:
                entry["problem"] = t.registry.problems[model.id]
            data.append(entry)
        local = await local_models(t)
        for svc in t.config.services.values():
            entry = {
                "id": svc.id, "object": "model", "created": 0, "owned_by": "tokenia",
                "type": svc.type, "provider": svc.provider, "model": svc.model,
                "description": svc.description, "status": service_status(svc, local),
            }
            if svc.id in local:  # what the local server adds: loras, memory, prompt_expander
                entry.update({key: local[svc.id][key] for key in ("loras", "memory", "prompt_expander")
                              if key in local[svc.id]})
            data.append(entry)
        return {"object": "list", "data": data}

    def default_tools(t: Tokenia, model_id: str) -> list[str]:
        vendor = t.config.models[model_id].vendor
        if not VENDORS[vendor].supports_mcp:
            return []
        return [n for n in hub.tools.for_run(model_id, vendor) if n in tool_servers or n in hub.tools.servers]

    @app.get("/v1/tools")
    async def tool_list(request: Request) -> Any:
        """mcp.toml as it stands: every tool server (built-in groups with their tools; yours, without
        headers), the [attach] rules and what each agent model gets by default."""
        t = state(request)
        hub.refresh()
        base = str(request.base_url).rstrip("/")
        data = [{"name": name, "builtin": True, "url": f"{base}/mcp/{name}",
                 "description": server.instructions,
                 "tools": [{"name": tool.name, "description": (tool.description or "").strip().split("\n")[0]}
                           for tool in await server.list_tools()]}
                for name, server in tool_servers.items()]
        data += [{"name": name, "builtin": False, "url": server["url"], "exclusive": name in hub.tools.exclusive}
                 for name, server in hub.tools.servers.items()]
        return {
            "object": "list", "data": data,
            "attach": {key: list(names) for key, names in hub.tools.attach.items()},
            "defaults": {model_id: default_tools(t, model_id) for model_id in t.config.models},
        }

    @app.get("/v1/loras")
    async def loras(request: Request) -> Any:
        services = [svc for svc in local_services(state(request)) if svc.type == "image"]
        if not services:
            return {"object": "list", "data": [], "folder": None}
        at_server = [s for s in local_services(state(request)) if s.base_url == services[0].base_url]
        return renamed(answer(services[0], await send(request, services[0], "GET", "/loras", timeout=10)), at_server)

    def base_url(request: Request) -> str:
        return str(request.base_url).rstrip("/")

    async def help_text(request: Request) -> str:
        t = state(request)
        local: dict[str, str | None] = {}  # each local server's own manual, by its URL
        for svc in local_services(t):
            if svc.base_url not in local:
                try:
                    response = await t.http.get(svc.base_url.removesuffix("/v1") + "/help.md", timeout=3)
                    local[svc.base_url] = response.text if response.status_code == 200 else None
                except httpx.HTTPError:
                    local[svc.base_url] = None
        return manual.render(t, base_url(request), local)

    @app.get("/help")
    async def help_page(request: Request) -> Any:
        text = await help_text(request)
        if manual.wants_html(request.headers.get("accept", "")):
            return HTMLResponse(manual.to_html(text, base_url(request)))
        return PlainTextResponse(text, media_type="text/markdown; charset=utf-8")

    @app.get("/help.md")
    async def help_markdown(request: Request) -> Any:
        return PlainTextResponse(await help_text(request), media_type="text/markdown; charset=utf-8")

    app.include_router(router)
    app.include_router(services_router)
    app.router.routes.extend(tools.routes(tool_servers))
    app.state.hub = hub
    # The tools reach Tokenia's own API in process, as this machine (no key, no network).
    hub.api = httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 0)),
                                base_url="http://127.0.0.1")
    return app
