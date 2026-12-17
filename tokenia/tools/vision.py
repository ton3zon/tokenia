"""The vision group: describe_image, for agents whose own model can't see. It asks a chat model
that can (mcp.toml lists them; Tokenia's own /v1/chat/completions) about images in the
workspace. Questions and answers are not logged."""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import Context, FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from ..config import MediaTool
from . import files, group_server

MAX_IMAGES = 10


def create(cfg: MediaTool, hub: Any) -> FastMCP:
    models = cfg.models
    about = "\n".join(f"- {m}: {hub.config.services[m].description}" for m in models)
    mcp = group_server("vision", "Look at images: a model that sees answers questions about them. Models (the "
                                 "first is the default):\n" + about)

    @mcp.tool(structured_output=False)
    async def describe_image(images: list[str], ctx: Context,
                             question: str = "Describe this image in detail, including any text in it.",
                             model: str | None = None) -> str:
        """Ask about one or more images: what they show, text in them, how they differ, whether a
        result looks right. Returns the answer as text.

        images: 1-10 images: paths in the workspace, or http(s) or data: URLs.
        question: what you want to know (default: a detailed description).
        model: which vision model (default: the first listed).
        """
        model = model or models[0]
        if model not in models:
            raise ToolError(f"no vision model {model!r} here; there are {', '.join(models)}")
        if not 1 <= len(images) <= MAX_IMAGES:
            raise ToolError(f"images: give 1 to {MAX_IMAGES}")
        run = files.run_of(ctx, hub.runs)
        content: list[dict[str, Any]] = [{"type": "text", "text": question}]
        content += [{"type": "image_url", "image_url": {"url": files.image_url(run, given)}} for given in images]
        response = await hub.api.post("/v1/chat/completions", timeout=None,
                                      json={"model": model, "messages": [{"role": "user", "content": content}]})
        try:
            body = response.json()
        except ValueError:
            body = {}
        if response.status_code >= 400:
            raise ToolError((body.get("error") or {}).get("message") or f"{model} failed ({response.status_code})")
        try:
            answer = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise ToolError(f"{model} gave no answer") from None
        if isinstance(answer, list):  # content parts
            answer = "".join(part.get("text", "") for part in answer if isinstance(part, dict))
        return (answer or "").strip() or f"{model} gave an empty answer"

    return mcp
