"""Models at providers (``providers/<name>.toml``): any API in OpenAI's format, remote or on this
machine. Chat, images, speech and video go through as they are, with the provider's model name;
only model names in the answers are changed back to ours.

Nothing here is stored: requests go to the provider and its answer comes back.
"""

from __future__ import annotations

import asyncio
import json as jsonlib
import logging
import re
from typing import Any, AsyncIterator, Iterable

import httpx
from fastapi import APIRouter, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ValidationError

from .config import ServiceModel
from .errors import ApiError, bad_request, not_found

router = APIRouter()

log = logging.getLogger("tokenia.services")


def state(request: Request) -> Any:
    return request.app.state.tokenia


def service(request: Request, model: Any, kind: str) -> ServiceModel:
    """The model a request names; with no model, the only one of its type (if there is one)."""

    choices = [s for s in state(request).config.services.values() if s.type == kind]
    hint = f"one of: {', '.join(s.id for s in choices)}" if choices else f"none is configured for {kind}"
    if model is None or model == "":
        if len(choices) == 1:
            return choices[0]
        raise bad_request(f"model is required; {hint}", "model")
    svc = state(request).config.services.get(model) if isinstance(model, str) else None
    if svc is None or svc.type != kind:
        raise bad_request(f"model {model!r} cannot do {kind}; {hint}", "model")
    return svc


def headers(svc: ServiceModel) -> dict[str, str]:
    return {"Authorization": f"Bearer {svc.api_key}"} if svc.api_key else {}


def timeout_for(request: Request, svc: ServiceModel) -> float:
    config = state(request).config
    return svc.timeout or {"chat": config.chat_timeout_seconds, "image": config.image_timeout_seconds,
                           "audio": config.audio_timeout_seconds, "video": config.video_timeout_seconds}[svc.type]


# Where an answer names models (a name, or a list of names); nothing else is touched (text, paths).
NAME_KEYS = ("model", "id", "models", "loaded", "unloaded")


def renamed(value: Any, services: Iterable[ServiceModel]) -> Any:
    """An answer with the provider's model names replaced by ours, in the fields that name models."""
    names = {svc.model: svc.id for svc in services}

    def name(item: Any) -> Any:
        if isinstance(item, str):
            return names.get(item, item)
        return [names.get(sub, sub) if isinstance(sub, str) else walk(sub) for sub in item] \
            if isinstance(item, list) else walk(item)

    def walk(item: Any) -> Any:
        if isinstance(item, dict):
            return {key: name(sub) if key in NAME_KEYS else walk(sub) for key, sub in item.items()}
        return [walk(sub) for sub in item] if isinstance(item, list) else item

    return walk(value)


# A prompt too long for the model, in the words of various servers (llama.cpp, vLLM/SGLang, others).
CONTEXT_OVERFLOW = re.compile(r"exceeds? max message tokens|exceeds the available context size|maximum context length", re.I)


def upstream_error(svc: ServiceModel, response: httpx.Response) -> ApiError:
    who = svc.who
    error: dict[str, Any] = {}
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict):
        error = body.get("error") if isinstance(body.get("error"), dict) else body
    message = str(error.get("message") or error.get("msg") or response.text[:300] or response.reason_phrase)
    code = str(error["code"]) if error.get("code") is not None else None
    kind = error.get("type") if isinstance(error.get("type"), str) else None
    param = error.get("param") if isinstance(error.get("param"), str) else None
    status = response.status_code
    if status in (401, 403):
        return ApiError(502, f"{who} refused Tokenia's API key: {message}", "upstream_error", code=code)
    if status == 402:
        return ApiError(402, f"{who}: the account's balance or key budget is used up ({message})", "insufficient_quota",
                        code=code)
    if status == 429:
        return ApiError(429, f"{who}: {message}", "rate_limit_error", code=code)
    if 400 <= status < 500 and CONTEXT_OVERFLOW.search(message):
        # OpenAI's form, which agents such as OpenCode recognise and answer by compacting.
        return ApiError(400, f"{who}: the input exceeds the context window of {svc.id} ({message})",
                        code="context_length_exceeded")
    if 400 <= status < 500 or status == 503:  # 503: busy, or no memory to load a model
        return ApiError(status, f"{who}: {message}", kind or ("server_error" if status == 503 else "invalid_request_error"),
                        param, code)
    return ApiError(502, f"{who} failed (HTTP {status}): {message}", "upstream_error", code=code)


def transport_error(svc: ServiceModel, exc: Exception) -> ApiError:
    if isinstance(exc, httpx.TimeoutException):
        return ApiError(504, f"{svc.who} did not answer in time", "timeout_error")
    if svc.local:
        return ApiError(503, f"{svc.who} ({svc.base_url}) is not answering ({type(exc).__name__}); is it running?",
                        "server_error")
    return ApiError(502, f"{svc.who} is unreachable ({type(exc).__name__})", "upstream_error")


async def send(request: Request, svc: ServiceModel, method: str, path: str, *, stream: bool = False,
               timeout: float | None = None, **kwargs: Any) -> httpx.Response:
    """One request to the provider. Stops if our client disconnects before the answer starts;
    with ``stream`` the body is left to read (see ``relay``)."""

    http = state(request).http
    upstream = http.build_request(method, svc.base_url + path, headers=headers(svc),
                                  timeout=timeout or timeout_for(request, svc), **kwargs)
    task = asyncio.ensure_future(http.send(upstream, stream=True))
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=1)
            if done:
                break
            if await request.is_disconnected():
                task.cancel()  # closing the connection stops the job there
                raise ApiError(499, "the client disconnected", "cancelled")
        response = task.result()
        if response.status_code >= 400 or not stream:
            await response.aread()
            await response.aclose()
    except httpx.HTTPError as exc:
        raise transport_error(svc, exc) from None
    if response.status_code >= 400:
        raise upstream_error(svc, response)
    return response


def answer(svc: ServiceModel, response: httpx.Response) -> Any:
    try:
        return response.json() if response.content else {}
    except ValueError:
        raise ApiError(502, f"{svc.who} answered with something that isn't JSON", "upstream_error") from None


def relay(response: httpx.Response, media_type: str, extra_headers: dict[str, str] | None = None,
          rename: list[ServiceModel] | None = None) -> StreamingResponse:
    """Pass a provider's streamed body through; closing it if our client leaves. With `rename`, a
    stream of events whose JSON data has the provider's model names replaced by ours."""

    async def body() -> AsyncIterator[bytes]:
        try:
            if rename is None:
                async for chunk in response.aiter_bytes():  # decoded: no Content-Encoding is passed on
                    yield chunk
                return
            async for line in response.aiter_lines():
                if line.startswith("data:") and line[5:].strip().startswith("{"):
                    try:
                        line = "data: " + jsonlib.dumps(renamed(jsonlib.loads(line[5:]), rename), ensure_ascii=False,
                                                        separators=(",", ":"))
                    except ValueError:
                        pass
                yield (line + "\n").encode()
        except httpx.HTTPError as exc:  # the provider broke off mid-answer
            log.warning("%s broke off a streamed answer (%s)", rename[0].who if rename else "a provider",
                        type(exc).__name__)
            if rename is not None:  # events: end with an error event, as providers do
                error = transport_error(rename[0], exc)
                yield ("data: " + jsonlib.dumps(error.body(), separators=(",", ":")) + "\n\n").encode()
        finally:
            await response.aclose()

    return StreamingResponse(body(), media_type=media_type, headers=extra_headers)


def validated(model: type[BaseModel], data: dict[str, Any]) -> Any:
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        raise RequestValidationError([{**e, "loc": ("body", *e["loc"])} for e in exc.errors()]) from None


async def form_or_json(request: Request) -> tuple[dict[str, Any], dict[str, list[tuple[bytes, str | None]]]]:
    """A request body as fields plus uploaded files (by field name, ``[]`` removed)."""

    if request.headers.get("content-type", "").startswith("multipart/form-data"):
        form = await request.form()
        fields: dict[str, Any] = {}
        files: dict[str, list[tuple[bytes, str | None]]] = {}
        for key, value in form.multi_items():
            name = key.removesuffix("[]")
            if isinstance(value, str):
                fields[name] = value
            else:
                files.setdefault(name, []).append((await value.read(), value.content_type))
        return fields, files
    try:
        body = await request.json()
    except ValueError:
        raise bad_request("the body must be JSON or multipart/form-data") from None
    if not isinstance(body, dict):
        raise bad_request("the body must be a JSON object")
    return body, {}


def payload(svc: ServiceModel, fields: dict[str, Any]) -> dict[str, Any]:
    """The caller's fields, with the provider's model name and the provider file's ``body``
    (which wins inside the caller's tables, e.g. a privacy flag the caller may not turn off)."""

    out = {**fields, "model": svc.model}
    for name, value in svc.body.items():
        out[name] = {**out[name], **value} if isinstance(out.get(name), dict) and isinstance(value, dict) else value
    return out


async def forward(request: Request, kind: str, path: str, *, stream: bool = False) -> tuple[ServiceModel, httpx.Response]:
    """A JSON or multipart request, passed on as it came: every field, every file."""

    fields, files = await form_or_json(request)
    svc = service(request, fields.get("model"), kind)
    fields = payload(svc, fields)
    if not files:
        return svc, await send(request, svc, "POST", path, json=fields, stream=stream)
    parts = [(name, (f"{name}-{i}", data, content_type or "application/octet-stream"))
             for name, items in files.items() for i, (data, content_type) in enumerate(items)]
    form = {key: value if isinstance(value, str) else jsonlib.dumps(value) for key, value in fields.items()}
    return svc, await send(request, svc, "POST", path, data=form, files=parts, stream=stream)


# Chat ---------------------------------------------------------------------------


async def proxy_chat(request: Request, svc: ServiceModel, body: dict[str, Any]) -> Any:
    """Forward an OpenAI chat request as it is, with the provider's model name."""

    fields = payload(svc, body)
    if fields.get("stream"):
        response = await send(request, svc, "POST", "/chat/completions", json=fields, stream=True)
        return relay(response, "text/event-stream", {"Cache-Control": "no-cache"}, rename=[svc])
    return renamed(answer(svc, await send(request, svc, "POST", "/chat/completions", json=fields)), [svc])


# Images and speech ----------------------------------------------------------------


@router.post("/v1/images/generations")
async def image_generations(request: Request) -> Any:
    svc, response = await forward(request, "image", "/images/generations")
    return renamed(answer(svc, response), [svc])


@router.post("/v1/images/edits")
async def image_edits(request: Request) -> Any:
    svc, response = await forward(request, "image", "/images/edits")
    return renamed(answer(svc, response), [svc])


@router.post("/v1/audio/speech")
async def audio_speech(request: Request) -> Any:
    _, response = await forward(request, "audio", "/audio/speech", stream=True)
    extra = {name: response.headers[name] for name in ("x-audio-duration",) if name in response.headers}
    return relay(response, response.headers.get("content-type", "audio/mpeg"), extra)


# Video: a background job at the provider --------------------------------------------


def video_id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", value) or ".." in value:  # never a path
        raise not_found(f"no video {value!r}")
    return value


async def at_video_provider(request: Request, method: str, path: str, **kwargs: Any) -> tuple[list[ServiceModel], httpx.Response]:
    """A video job's request, to the provider that has it: each provider with video models in
    turn, until one doesn't answer 404."""

    providers: dict[str, list[ServiceModel]] = {}
    for svc in state(request).config.services.values():
        if svc.type == "video":
            providers.setdefault(svc.provider, []).append(svc)
    if not providers:
        raise ApiError(503, "no video model is configured", "server_error")
    for i, services in enumerate(providers.values()):
        try:
            return services, await send(request, services[0], method, path, **kwargs)
        except ApiError as exc:
            if exc.status != 404 or i == len(providers) - 1:
                raise
    raise AssertionError("unreachable")


@router.post("/v1/videos")
async def create_video(request: Request) -> Any:
    svc, response = await forward(request, "video", "/videos")
    return renamed(answer(svc, response), [svc])


@router.get("/v1/videos/{video}")
async def get_video(video: str, request: Request) -> Any:
    services, response = await at_video_provider(request, "GET", f"/videos/{video_id(video)}")
    return renamed(answer(services[0], response), services)


@router.get("/v1/videos/{video}/content")
async def video_content(video: str, request: Request) -> Any:
    _, response = await at_video_provider(request, "GET", f"/videos/{video_id(video)}/content",
                                          params=dict(request.query_params), stream=True)
    length = response.headers.get("content-length")
    exact = length and "content-encoding" not in response.headers
    return relay(response, response.headers.get("content-type", "application/octet-stream"),
                 {"Content-Length": length} if exact else None)


@router.delete("/v1/videos/{video}")
async def delete_video(video: str, request: Request) -> Any:
    services, response = await at_video_provider(request, "DELETE", f"/videos/{video_id(video)}")
    return renamed(answer(services[0], response), services)
