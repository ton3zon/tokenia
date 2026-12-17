"""The image group: generate_image, edit_image and list_loras, on the image models mcp.toml
lists (Tokenia's own /v1/images, so each model works as it does through the API).

Files go to the run's workspace (``folder``, default from mcp.toml); an outside MCP client gets
the images inline. Prompts are not logged."""

from __future__ import annotations

import base64
import json
import re
from typing import Any

from mcp.server.fastmcp import Context, FastMCP, Image
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import TextContent

from ..config import MediaTool
from . import call, files, group_server

# Fields beyond OpenAI's that a local image server may take; passed to a local model as given
# (it answers if it doesn't know one), refused for the others.
LOCAL_ONLY = ("loras", "steps", "guidance", "negative_prompt", "prompt_expand")


def describe(cfg: MediaTool, hub: Any) -> str:
    rows = []
    for model_id in cfg.models:
        svc = hub.config.services[model_id]
        local = f" (local: may take {', '.join(LOCAL_ONLY)})" if svc.local else ""
        rows.append(f"- {model_id}: {svc.description}{local}")
    return "Image models (the first is the default):\n" + "\n".join(rows)


def create(cfg: MediaTool, hub: Any) -> FastMCP:
    mcp = group_server("image", "Make and edit images. " + describe(cfg, hub))
    models = cfg.models

    def fields_for(model: str | None, prompt: str, options: dict[str, Any]) -> dict[str, Any]:
        model = model or models[0]
        if model not in models:
            raise ToolError(f"no image model {model!r} here; there are {', '.join(models)}")
        given = {k: v for k, v in options.items() if v is not None}
        if not hub.config.services[model].local:
            local_only = [k for k in LOCAL_ONLY if k in given]
            if local_only:
                raise ToolError(f"{', '.join(local_only)} only work with a local model "
                                f"({', '.join(m for m in models if hub.config.services[m].local) or 'none here'})")
        return {"model": model, "prompt": prompt, "response_format": "b64_json", **given}

    def target_for(run: dict[str, Any] | None, folder: str | None) -> Any:
        """Where the files go, checked before the (paid) call."""
        return files.folder_for(run, folder, cfg.folder) if run is not None else None

    async def finish(result: dict[str, Any], prompt: str, run: dict[str, Any] | None, target: Any,
                     name: str | None) -> list[Any]:
        items = result.get("data") or []
        fmt = str(result.get("output_format") or "png").lower()
        fmt = fmt if re.fullmatch(r"[a-z0-9]{1,5}", fmt) else "png"  # it becomes the file's extension
        about = ", ".join(str(x) for x in (result.get("model"), result.get("size"),
                                           f"seed {result['seed']}" if result.get("seed") is not None else None) if x)
        if run is None:  # an outside client: the images themselves
            return [TextContent(type="text", text=f"{len(items)} image(s), {about}")] + [
                Image(data=base64.b64decode(item["b64_json"]), format=fmt) for item in items]
        base = files.stem(prompt, name)
        saved = [files.shown(run, files.save(target, base, fmt, base64.b64decode(item["b64_json"]))) for item in items]
        revised = result.get("revised_prompt") or (items[0].get("revised_prompt") if items else None)
        text = "Saved " + ", ".join(saved) + (f" ({about})" if about else "")
        return [TextContent(type="text", text=text + (f"\nRevised prompt: {revised}" if revised else ""))]

    @mcp.tool(structured_output=False)
    async def generate_image(prompt: str, ctx: Context, model: str | None = None, size: str | None = None,
                             n: int = 1, seed: int | None = None, folder: str | None = None,
                             name: str | None = None, loras: list[str] | None = None, steps: int | None = None,
                             guidance: float | None = None, negative_prompt: str | None = None,
                             prompt_expand: bool | None = None, background: str | None = None) -> list[Any]:
        """Make images from a description and save them in the workspace. Returns the saved paths.

        prompt: what to draw, in detail (subject, style, lighting, text in quotes).
        model: which image model (see the server's list; default: the first).
        size: WIDTHxHEIGHT, e.g. 1024x1024 or 1536x1024.
        n: how many images, 1-4.
        seed: repeat a result exactly with the same seed and settings.
        folder: where to save, relative to the workspace (default: media).
        name: file name without extension (default: from the prompt).
        Optional fields beyond OpenAI's, for a local model only, passed to it as given; they work
        if its server takes them:
        loras: LoRA names, optionally with a scale: ["ink:0.8"] (see list_loras).
        steps, guidance, negative_prompt: sampling; a negative prompt usually needs guidance above 1.
        prompt_expand: let a prompt expander enrich a short prompt first.
        background: "transparent" for a cutout with alpha, if the model can (OpenAI's field).
        """
        body = fields_for(model, prompt, {"size": size, "n": n if n != 1 else None, "seed": seed, "loras": loras,
                                          "steps": steps, "guidance": guidance, "negative_prompt": negative_prompt,
                                          "prompt_expand": prompt_expand, "background": background})
        run = files.run_of(ctx, hub.runs)
        target = target_for(run, folder)
        return await finish(await call(hub, "/v1/images/generations", json=body), prompt, run, target, name)

    @mcp.tool(structured_output=False)
    async def edit_image(prompt: str, images: list[str], ctx: Context, mask: str | None = None,
                         model: str | None = None, size: str | None = None, n: int = 1, seed: int | None = None,
                         folder: str | None = None, name: str | None = None, loras: list[str] | None = None,
                         steps: int | None = None, guidance: float | None = None,
                         negative_prompt: str | None = None) -> list[Any]:
        """Change images, or combine several, following an instruction; saves the results in the workspace.

        prompt: the instruction, e.g. "make it night" or "put the cat from image 1 on the bench in image 2".
        images: image files, as paths in the workspace (how many a model takes is up to it).
        mask: a PNG the size of the first image marking where to change, if the model takes one
            (OpenAI's: transparent there; see the model's description for others).
        Other fields as in generate_image.
        """
        run = files.run_of(ctx, hub.runs)
        fields = fields_for(model, prompt, {"size": size, "n": n if n != 1 else None, "seed": seed, "loras": loras,
                                            "steps": steps, "guidance": guidance, "negative_prompt": negative_prompt,
                                            "mask": mask})
        if not images:
            raise ToolError("images: give at least one image")
        target = target_for(run, folder)
        parts = [("image[]", (f"image-{i}", *files.read_input(run, given))) for i, given in enumerate(images)]
        if fields.pop("mask", None):
            parts.append(("mask", ("mask", *files.read_input(run, mask))))
        form = {k: v if isinstance(v, str) else json.dumps(v) for k, v in fields.items()}
        return await finish(await call(hub, "/v1/images/edits", data=form, files=parts), prompt, run, target, name)

    if any(hub.config.services[m].local for m in models):
        @mcp.tool(structured_output=False)
        async def list_loras() -> str:
            """The LoRAs a local image model's server offers (if it lists them), and whether each can be used."""
            response = await hub.api.get("/v1/loras", timeout=30)
            data = response.json().get("data") or [] if response.status_code == 200 else None
            if data is None:
                raise ToolError("the local image server is not answering, or lists no LoRAs")
            if not data:
                return "No LoRAs installed."
            return "\n".join(f"- {l['name']}" + ("" if l.get("usable", True) else f" (can't be used: {l.get('problem')})")
                             for l in data)

    return mcp
