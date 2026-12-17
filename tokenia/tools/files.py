"""Files for the built-in groups: what a run may read (its workspace and scope) and where the
files a tool makes go (a folder in its workspace, or in its scope)."""

from __future__ import annotations

import base64
import mimetypes
import re
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import Context
from mcp.server.fastmcp.exceptions import ToolError

MAX_INPUT = 50 * 1024**2  # bytes, one input file


def run_of(ctx: Context | None, runs: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """The agent run calling, if it is one of Tokenia's (else an outside MCP client)."""
    from . import RUN_HEADER

    request = ctx.request_context.request if ctx is not None else None
    token = request.headers.get(RUN_HEADER) if request is not None else None
    return runs.get(token) if token else None


def roots(run: dict[str, Any]) -> list[Path]:
    return [Path(run["workspace"]).resolve()] + [Path(p).resolve() for p in run.get("scope") or []]


def inside(path: Path, run: dict[str, Any]) -> bool:
    return any(path == root or root in path.parents for root in roots(run))


def resolve(run: dict[str, Any], given: str) -> Path:
    """A path the run names: relative to its workspace, and inside its workspace or scope."""
    path = (Path(run["workspace"]) / Path(given).expanduser()).resolve()
    if not inside(path, run):
        raise ToolError(f"{given} is outside this run's workspace and scope")
    return path


def decoded(data: str, what: str) -> bytes:
    """Base64 input, within MAX_INPUT; bad base64 is the caller's error, not a crash."""
    data = "".join(data.split())
    if len(data) * 3 // 4 > MAX_INPUT:
        raise ToolError(f"{what} is over {MAX_INPUT // 1024**2} MB")
    try:
        return base64.b64decode(data, validate=True)
    except ValueError:  # binascii.Error too
        raise ToolError(f"{what} must be base64 (or give a path in the workspace)") from None


def read_input(run: dict[str, Any] | None, given: str) -> tuple[bytes, str]:
    """An input file: a path in the run's workspace or scope, a data: URL or plain base64.
    Returns its bytes and content type."""
    if given.startswith("data:"):
        head, _, data = given.partition(",")
        return decoded(data, "a data: URL"), head[5:].split(";")[0] or "application/octet-stream"
    if run is None:
        return decoded(given, "from outside an agent run, an input"), "application/octet-stream"
    path = resolve(run, given)
    if not path.is_file():
        raise ToolError(f"no file {given}")
    if path.stat().st_size > MAX_INPUT:
        raise ToolError(f"{given} is over {MAX_INPUT // 1024**2} MB")
    return path.read_bytes(), mimetypes.guess_type(path.name)[0] or "application/octet-stream"


def image_url(run: dict[str, Any] | None, given: str) -> str:
    """An image for a model that takes URLs: http(s) and data: URLs as given, a path (or base64)
    as a data: URL."""
    if given.startswith(("http://", "https://", "data:")):
        return given
    data, kind = read_input(run, given)
    if not kind.startswith("image/"):
        kind = mimetypes.guess_type(given)[0] or "image/png"
    return f"data:{kind};base64,{base64.b64encode(data).decode()}"


def folder_for(run: dict[str, Any], folder: str | None, default: str) -> Path:
    path = resolve(run, folder or default)
    if path.exists() and not path.is_dir():
        raise ToolError(f"{folder or default} is a file, not a folder")
    path.mkdir(parents=True, exist_ok=True)
    return path


def stem(text: str, name: str | None) -> str:
    """A file name from the caller's name, or from the prompt's first words."""
    base = name or "-".join(re.findall(r"[a-z0-9]+", text.lower())[:6]) or "file"
    base = re.sub(r"\.(png|jpe?g|webp|gif|mp3|mp4|wav|ogg|opus|pcm|flac|aac|m4a|mov|webm)$", "", base, flags=re.I)
    base = re.sub(r"[^A-Za-z0-9._-]+", "-", base).strip("-.") or "file"
    return base[:60]


def save(folder: Path, base: str, ext: str, data: bytes) -> Path:
    """Write without overwriting: base.ext, else base-2.ext, ... Created exclusively, so neither a
    file that appears meanwhile nor a symlink (dangling or not) is ever written through."""
    path, n = folder / f"{base}.{ext}", 2
    while True:
        try:
            with open(path, "xb") as out:
                out.write(data)
            return path
        except FileExistsError:
            path, n = folder / f"{base}-{n}.{ext}", n + 1


def shown(run: dict[str, Any], path: Path) -> str:
    """The path as the agent knows it: relative to its workspace when inside it."""
    workspace = Path(run["workspace"]).resolve()
    return str(path.relative_to(workspace)) if workspace in path.parents else str(path)

