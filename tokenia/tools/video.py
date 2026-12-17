"""The video group: start_video, video_status and cancel_video, on the video models mcp.toml lists
(Tokenia's own /v1/videos: a background job at the provider).

A finished video is saved by video_status, with its last frame, in the run's workspace
(``folder``, default from mcp.toml, or the one start_video was given); an outside MCP client gets
the download address instead. Prompts are not logged."""

from __future__ import annotations

import asyncio
import re
import time
from typing import Any

from mcp.server.fastmcp import Context, FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from ..config import MediaTool
from . import call, files, group_server

POLL_SECONDS = 5  # between checks while video_status waits
MAX_WAIT = 300  # seconds video_status may wait (the attached groups' tool timeout is longer)
JOBS_KEPT = 500  # the jobs remembered (folder and name to save to; what was saved)
VIDEO_ID = re.compile(r"[A-Za-z0-9_.-]{1,128}")


def checked(video_id: str) -> str:
    """A job id safe in Tokenia's own API paths (no "/" and no "..": a path, not a way out of it)."""
    if not VIDEO_ID.fullmatch(video_id) or ".." in video_id:
        raise ToolError(f"no video {video_id!r}: give the id start_video returned")
    return video_id


def create(cfg: MediaTool, hub: Any) -> FastMCP:
    models = cfg.models
    about = "\n".join(f"- {m}: {hub.config.services[m].description}" for m in models)
    mcp = group_server("video", "Make short videos. A video is a background job of a few minutes: "
                                "start_video, then video_status (it can wait, and saves the video when it "
                                "is done). Video models (the first is the default):\n" + about)
    # (workspace, video id) -> {"folder", "name", "saved"}: each run's own, never another workspace's
    jobs: dict[tuple[str, str], dict[str, Any]] = {}

    @mcp.tool(structured_output=False)
    async def start_video(prompt: str, ctx: Context, model: str | None = None, first_frame: str | None = None,
                          last_frame: str | None = None, references: list[str] | None = None,
                          seconds: int | None = None, ratio: str | None = None, resolution: str | None = None,
                          audio: bool | None = None, seed: int | None = None, folder: str | None = None,
                          name: str | None = None) -> str:
        """Start making a video; returns its job id at once. Then call video_status with the id
        (with wait, to block until it is done): it saves the video in the workspace.

        prompt: what happens, in detail: subject, action, camera movement, style, sound.
        model: which video model (see the server's list; default: the first).
        first_frame: an image to start from (a path in the workspace, or an http(s) URL).
        seconds: length, e.g. 5 or 10 (what a model takes is up to it).
        folder: where video_status saves it, relative to the workspace (default: media).
        name: file name without extension (default: from the prompt).

        Optional fields beyond OpenAI's, passed to the model's provider as given; they work if it
        takes them (else it may refuse the job or ignore them):
        last_frame: an image to end on (with first_frame: a transition between the two).
        references: images for characters, objects or style (not frames), as "references" with
            an image_url each; refer to them in the prompt as "image 1", "image 2", ...
        ratio: an aspect ratio such as 16:9 or 9:16. resolution: such as 720p or 1080p.
        audio: whether to make sound with the video (as "generate_audio").
        seed: repeat a result with the same seed and settings.
        """
        model = model or models[0]
        if model not in models:
            raise ToolError(f"no video model {model!r} here; there are {', '.join(models)}")
        run = files.run_of(ctx, hub.runs)
        if run is not None:
            files.folder_for(run, folder, cfg.folder)  # a wrong folder fails now, not when it is done
        body: dict[str, Any] = {"model": model, "prompt": prompt}
        for key, value in (("seconds", seconds), ("ratio", ratio), ("resolution", resolution),
                           ("generate_audio", audio), ("seed", seed)):
            if value is not None:
                body[key] = value
        if first_frame:
            body["input_reference"] = files.image_url(run, first_frame)
        refs = [{"image_url": files.image_url(run, last_frame), "role": "last_frame"}] if last_frame else []
        refs += [{"image_url": files.image_url(run, given)} for given in references or []]
        if refs:
            body["references"] = refs
        video = await call(hub, "/v1/videos", json=body)
        if not isinstance(video.get("id"), str) or not VIDEO_ID.fullmatch(video["id"]) or ".." in video["id"]:
            raise ToolError(f"the provider answered with no usable job id: {str(video.get('id'))[:80]!r}")
        if run is not None:
            jobs[(run["workspace"], video["id"])] = {"folder": folder, "name": files.stem(prompt, name), "saved": None}
        while len(jobs) > JOBS_KEPT:
            jobs.pop(next(iter(jobs)))
        shape = ", ".join(str(x) for x in (video.get("seconds") and f"{video['seconds']} s", video.get("ratio"),
                                           video.get("resolution")) if x)
        return (f"Started video {video['id']} ({model}{', ' + shape if shape else ''}). It takes a few minutes: "
                f'video_status("{video["id"]}", wait={MAX_WAIT}) waits for it and saves it.')

    async def save(run: dict[str, Any], video_id: str) -> list[str]:
        job = jobs.setdefault((run["workspace"], video_id),
                              {"folder": None, "name": files.stem("", f"video-{video_id[-12:]}"), "saved": None})
        if job["saved"] is None:
            target = files.folder_for(run, job["folder"], cfg.folder)
            response = await hub.api.get(f"/v1/videos/{video_id}/content", timeout=None)
            if response.status_code >= 400:
                raise ToolError(f"the video is done but could not be downloaded ({response.status_code})")
            saved = [files.save(target, job["name"], "mp4", response.content)]
            frame = await hub.api.get(f"/v1/videos/{video_id}/content", params={"variant": "last_frame"}, timeout=None)
            if frame.status_code < 400:  # nice to have
                ext = "jpg" if "jpeg" in frame.headers.get("content-type", "") else "png"
                saved.append(files.save(target, job["name"] + "-last", ext, frame.content))
            job["saved"] = [files.shown(run, path) for path in saved]
        return job["saved"]

    @mcp.tool(structured_output=False)
    async def video_status(id: str, ctx: Context, wait: int = 0) -> str:
        """A video job's state. When it is done, saves the video (mp4) and its last frame in the
        workspace and returns their paths; the last frame can be the next clip's first_frame.

        id: the job id start_video returned.
        wait: seconds to wait for it to finish (0-300) instead of answering at once.
        """
        id = checked(id)
        deadline = time.monotonic() + max(0, min(wait, MAX_WAIT))
        while True:
            video = await call(hub, f"/v1/videos/{id}", method="GET")
            status = video.get("status")
            if status not in ("queued", "in_progress") or time.monotonic() >= deadline:
                break
            await asyncio.sleep(min(POLL_SECONDS, max(0.0, deadline - time.monotonic())))
        if status == "failed":
            error = video.get("error") or {}
            return f"Video {id} failed: {error.get('message') or error.get('code') or 'no reason given'}"
        if status != "completed":
            since = f" for {int(time.time() - video['created_at'])} s" if video.get("created_at") else ""
            return f"Video {id} is {status.replace('_', ' ')}{since}; ask again later (with wait to block)."
        about = ", ".join(str(x) for x in (video.get("model"), video.get("seconds") and f"{video['seconds']} s",
                                           video.get("ratio"), video.get("resolution"),
                                           video.get("seed") is not None and f"seed {video['seed']}") if x)
        run = files.run_of(ctx, hub.runs)
        if run is None:  # an outside client: where to get it
            return f"Video {id} is done ({about}). Download it from GET /v1/videos/{id}/content."
        return f"Video {id} is done ({about}). Saved " + ", ".join(await save(run, id))

    @mcp.tool(structured_output=False)
    async def cancel_video(id: str) -> str:
        """Cancel a video job (or delete a finished one at the provider).

        id: the job id start_video returned.
        """
        id = checked(id)
        await call(hub, f"/v1/videos/{id}", method="DELETE")
        for key in [key for key in jobs if key[1] == id]:
            jobs.pop(key)
        return f"Video {id} cancelled."

    return mcp
