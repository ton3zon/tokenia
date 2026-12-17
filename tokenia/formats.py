"""OpenAI wire formats: Responses objects and events, Chat Completions chunks."""

from __future__ import annotations

import json
from typing import Any, AsyncIterator


def message_item(response_id: str, text: str, status: str) -> dict[str, Any]:
    return {
        "id": "msg_" + response_id.removeprefix("resp_"),
        "type": "message",
        "role": "assistant",
        "status": status,
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


ERROR_TEXT = {
    "interrupted": "Tokenia restarted while this response was running",
    "usage_limited": "the plan's usage limit is reached",
}


def error_object(message: str | None, info: dict[str, Any] | None) -> dict[str, Any] | None:
    """A response's error: {"code", "message"}, plus details for the codes callers act on:
    interrupted (Tokenia restarted mid-turn), usage_limited (vendor, window?, resets_at?)."""
    if not message and not info:
        return None
    info = info or {}
    code = info.get("code", "agent_error")
    return {"code": code, "message": message or ERROR_TEXT.get(code, code),
            **{k: v for k, v in info.items() if k != "code"}}


def response_object(
    *,
    id: str,
    model: str,
    status: str,
    created_at: int,
    background: bool,
    session_id: str | None,
    text: str | None,
    usage: dict[str, Any] | None,
    error: str | None,
    parts: list[str] | None = None,
    still_running: list[dict[str, str]] | None = None,
    error_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    output = []
    item_status = "completed" if status == "completed" else "in_progress" if status in ("queued", "in_progress") else "incomplete"
    if parts and len(parts) > 1:
        # One message item per reply, in order: the last is the agent's final reply.
        for n, part in enumerate(parts, 1):
            item = message_item(id, part, item_status if n == len(parts) else "completed")
            if n > 1:
                item["id"] += f"_{n}"
            output.append(item)
    elif text:
        output.append(message_item(id, text, item_status))
    extra = {"still_running": still_running} if still_running is not None else {}
    return {
        "id": id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "background": background,
        "model": model,
        "conversation": {"id": session_id} if session_id else None,
        "output": output,
        "error": error_object(error, error_info),
        "incomplete_details": None,
        "usage": usage,
        "instructions": None,
        "metadata": {},
        "parallel_tool_calls": False,
        "temperature": None,
        "top_p": None,
        "tool_choice": "none",
        "tools": [],
        **extra,
    }


async def response_events(
    snapshot: Any,  # callable returning the current response object
    deltas: AsyncIterator[Any],
    starting_after: int | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """The Responses streaming event sequence; sequence numbers are positional,
    so a client can resume with ``starting_after``."""

    sequence = -1
    after = -1 if starting_after is None else starting_after

    def event(kind: str, **fields: Any) -> dict[str, Any] | None:
        nonlocal sequence
        sequence += 1
        return {"type": kind, "sequence_number": sequence, **fields} if sequence > after else None

    first = snapshot()
    base = "msg_" + first["id"].removeprefix("resp_")
    items: list[dict[str, Any]] = []  # what was streamed, by output_index: replies and activity
    message: dict[str, Any] | None = None  # the reply being streamed: {"index", "id", "text"}
    replies = 0

    def open_message() -> list[dict[str, Any] | None]:
        nonlocal message, replies
        replies += 1
        message = {"index": len(items), "id": base if replies == 1 else f"{base}_{replies}", "text": []}
        items.append({"type": "message"})
        empty = {**message_item(first["id"], "", "in_progress"), "id": message["id"], "content": []}
        return [event("response.output_item.added", output_index=message["index"], item=empty),
                event("response.content_part.added", item_id=message["id"], output_index=message["index"],
                      content_index=0, part={"type": "output_text", "text": "", "annotations": []})]

    def close_message(status: str) -> list[dict[str, Any] | None]:
        nonlocal message
        if message is None:
            return []
        done, full = message, "".join(message["text"])
        message = None
        item = {**message_item(first["id"], full, status), "id": done["id"]}
        items[done["index"]] = {**item, "content": [{**item["content"][0], "text": full.strip()}]}
        return [event("response.output_text.done", item_id=done["id"], output_index=done["index"], content_index=0, text=full),
                event("response.content_part.done", item_id=done["id"], output_index=done["index"], content_index=0,
                      part={"type": "output_text", "text": full, "annotations": []}),
                event("response.output_item.done", output_index=done["index"], item=item)]

    opening = [event("response.created", response=first), event("response.in_progress", response=first), *open_message()]
    for item in opening:
        if item:
            yield item
    places: dict[str, int] = {}  # activity id -> its output_index
    async for delta in deltas:
        steps: list[dict[str, Any] | None] = []
        if isinstance(delta, str):
            if message is None:
                steps += open_message()  # the agent's next reply (after background work)
            assert message is not None
            message["text"].append(delta)
            steps.append(event("response.output_text.delta", item_id=message["id"], output_index=message["index"],
                               content_index=0, delta=delta))
        elif delta.get("type") == "part":
            steps += close_message("completed")
        elif delta.get("type") == "agent_activity":
            if delta["id"] not in places:
                places[delta["id"]] = len(items)
                items.append(delta)
                steps.append(event("response.output_item.added", output_index=places[delta["id"]], item=delta))
            items[places[delta["id"]]] = delta
            if delta["status"] != "in_progress":
                steps.append(event("response.output_item.done", output_index=places[delta["id"]], item=delta))
        for item in steps:
            if item:
                yield item
    final = snapshot()
    closing = close_message("completed" if final["status"] == "completed" else "incomplete")
    # The stream's own account of the output, every streamed item at its index (activity is live only:
    # GET without stream has the replies alone).
    final = {**final, "output": [item for item in items if item.get("type") != "message" or "content" in item]}
    closing.append(event("response.completed" if final["status"] == "completed" else "response.failed", response=final))
    for item in closing:
        if item:
            yield item


def sse(data: dict[str, Any] | str, event: str | None = None) -> bytes:
    body = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    prefix = f"event: {event}\n" if event else ""
    return f"{prefix}data: {body}\n\n".encode()


def chat_chunk(id: str, created: int, model: str, delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
    return {
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def chat_usage(usage: dict[str, Any] | None) -> dict[str, int]:
    usage = usage or {}
    prompt, completion = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}
