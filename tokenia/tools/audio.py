"""The audio group: speak, on the audio models mcp.toml lists (Tokenia's own /v1/audio/speech).

The file goes to the run's workspace (``folder``, default from mcp.toml); an outside MCP client
gets the audio inline. Texts are not logged."""

from __future__ import annotations

import base64
from typing import Any, Literal

from mcp.server.fastmcp import Context, FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import AudioContent, TextContent

from ..config import MediaTool
from . import files, group_server

EXTENSIONS = {"mp3": ("mp3", "audio/mpeg"), "opus": ("ogg", "audio/ogg"), "wav": ("wav", "audio/wav"),
              "pcm": ("pcm", "audio/pcm")}


def create(cfg: MediaTool, hub: Any) -> FastMCP:
    models = cfg.models
    about = "\n".join(f"- {m}: {hub.config.services[m].description}" for m in models)
    mcp = group_server("audio", "Speech, voiceovers and sound effects as audio files. Audio models (the first "
                                "is the default):\n" + about)

    @mcp.tool(structured_output=False)
    async def speak(text: str, ctx: Context, instructions: str | None = None, voice: str | None = None,
                    speed: float = 1.0, volume: float = 1.0, pitch: int = 0,
                    format: Literal["mp3", "opus", "wav", "pcm"] = "mp3", model: str | None = None,
                    folder: str | None = None, name: str | None = None) -> list[Any]:
        """Turn text into speech (or a sound effect) and save it in the workspace. Returns the path
        and the length in seconds.

        text: what to say.
        instructions: how: tone, emotion, accent, pace, or a description of a sound effect.
        voice: an OpenAI voice name (alloy, nova, ...) or a provider speaker id; default: the model's.
        speed: 1 is normal (OpenAI's range: 0.25-4).
        volume (1 is normal), pitch (semitones, 0 is normal): optional fields beyond OpenAI's, sent
            only when changed; they work if the model's provider takes them.
        format: mp3 (default), opus, wav or pcm.
        folder: where to save, relative to the workspace (default: media).
        name: file name without extension (default: from the text).
        """
        model = model or models[0]
        if model not in models:
            raise ToolError(f"no audio model {model!r} here; there are {', '.join(models)}")
        run = files.run_of(ctx, hub.runs)
        target = files.folder_for(run, folder, cfg.folder) if run is not None else None  # before the paid call
        body: dict[str, Any] = {"model": model, "input": text, "response_format": format}
        for key, value, default in (("speed", speed, 1.0), ("volume", volume, 1.0), ("pitch", pitch, 0),
                                    ("instructions", instructions, None), ("voice", voice, None)):
            if value is not None and value != default and value != "":
                body[key] = value
        response = await hub.api.post("/v1/audio/speech", json=body, timeout=None)
        if response.status_code >= 400:
            try:
                message = response.json()["error"]["message"]
            except (ValueError, KeyError, TypeError):
                message = f"/v1/audio/speech failed ({response.status_code})"
            raise ToolError(message)
        audio = response.content
        ext, mime = EXTENSIONS[format]
        seconds = response.headers.get("x-audio-duration")
        length = f", {float(seconds):.1f} s" if seconds else ""
        if run is None or target is None:  # an outside client: the audio itself
            return [TextContent(type="text", text=f"{model}{length}"),
                    AudioContent(type="audio", data=base64.b64encode(audio).decode(), mimeType=mime)]
        path = files.save(target, files.stem(text, name), ext, audio)
        return [TextContent(type="text", text=f"Saved {files.shown(run, path)} ({model}{length})")]

    return mcp
