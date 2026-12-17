"""Resolve configured model names to what each CLI offers today.

A configured model may be a version pattern such as ``gpt-*-sol``: the ``*``
stands for a version number, and the newest matching model wins.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
from pathlib import Path

from ..config import Config, ModelConfig
from .base import output

log = logging.getLogger("tokenia.models")


def newest(pattern: str, candidates: list[str]) -> str | None:
    if "*" not in pattern:
        return pattern
    regex = re.compile("^" + re.escape(pattern).replace(r"\*", r"(\d+(?:\.\d+)*)") + "$")
    best: tuple[tuple[int, ...], str] | None = None
    for candidate in candidates:
        match = regex.match(candidate)
        if match:
            version = tuple(int(part) for part in match.group(1).split("."))
            if best is None or version > best[0]:
                best = (version, candidate)
    return best[1] if best else None


def codex_models() -> list[str]:
    home = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
    if not (home / "models_cache.json").exists():  # Codex writes it when it first lists its models
        raise RuntimeError("Codex hasn't listed its models yet: run `codex` once")
    data = json.loads((home / "models_cache.json").read_text())
    models = data.get("models", data) if isinstance(data, dict) else data
    return [m["slug"] for m in models if isinstance(m, dict) and m.get("slug") and m.get("visibility") != "hide"]


async def cursor_models(executable: str) -> list[str]:
    _, stdout, _ = await output([executable, "models"], timeout=60)
    return re.findall(r"^(\S+) - ", stdout, flags=re.MULTILINE)


class ModelRegistry:
    def __init__(self, config: Config):
        self.config = config
        self.resolved: dict[str, str] = {}
        self.problems: dict[str, str] = {}
        self.failures: dict[str, str] = {}  # the last refresh's listing errors, by vendor

    def executable(self, vendor: str) -> str:
        return self.config.executables[vendor]

    async def refresh(self) -> None:
        candidates: dict[str, list[str]] = {}
        self.failures: dict[str, str] = {}
        for vendor in {m.vendor for m in self.config.models.values() if "*" in m.model}:
            try:
                if vendor == "codex":
                    candidates[vendor] = codex_models()
                elif vendor == "cursor":
                    candidates[vendor] = await cursor_models(self.executable(vendor))
            except Exception as exc:  # keep the previous resolution on failure
                log.warning("could not list %s models: %s", vendor, type(exc).__name__)
                self.failures[vendor] = str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__
        for model in self.config.models.values():
            self._resolve(model, candidates)

    def _resolve(self, model: ModelConfig, candidates: dict[str, list[str]]) -> None:
        if shutil.which(self.executable(model.vendor)) is None:
            self.problems[model.id] = f"{self.executable(model.vendor)} is not installed"
            self.resolved.pop(model.id, None)
            return
        if model.vendor == "opencode":
            service = self.config.services.get(model.model)
            if service is None or service.type != "chat":
                self.problems[model.id] = (f"{model.model} is not a chat model here (is its provider's key in "
                                           "providers/ beside config.toml?)")
                self.resolved.pop(model.id, None)
                return
        if "*" in model.model and model.vendor not in candidates:
            if model.id not in self.resolved:
                self.problems[model.id] = (f"could not list {model.vendor} models: "
                                           f"{self.failures.get(model.vendor, 'unknown error')}")
            return
        value = newest(model.model, candidates.get(model.vendor, []))
        if value is None:
            self.problems[model.id] = f"no {model.vendor} model matches {model.model}"
            self.resolved.pop(model.id, None)
            return
        if self.resolved.get(model.id) != value:
            log.info("model %s -> %s", model.id, value)
        self.resolved[model.id] = value
        self.problems.pop(model.id, None)

    def status(self, model_id: str) -> str:
        return "ready" if model_id in self.resolved else "unavailable"
