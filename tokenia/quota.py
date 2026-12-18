"""Plan quotas of the subscription CLIs: how much of each usage window is left.

Claude Code reports them through its `/usage` command (text, no model call);
Codex through its app-server (`account/rateLimits/read`). Cursor's CLI reports
none. Each window gives the budget left and the time left, both in percent:
a budget ahead of the time means there is room to spare.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import time
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from .agents.claude_files import forget_project
from .agents.codex import ask as codex_ask
from .config import Config

WEEK = 7 * 86400

# "Current week (all models): 4% used · resets Dec 12, 2pm (America/Los_Angeles)"; newer versions add
# notes between them ("29% used · day 6 of 7 · resets ...").
CLAUDE_LINE = re.compile(r"^Current (?P<label>[^:]+): (?P<used>\d+(?:\.\d+)?)% used(?: · (?!resets )[^·]*)* · "
                         r"resets (?P<when>.+?) \((?P<tz>[^)]+)\)\s*$")
CLAUDE_TIME = re.compile(
    r"^(?:(?P<month>[A-Z][a-z]{2}) (?P<day>\d{1,2}),? (?:at )?)?(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?P<ampm>am|pm)$"
)


def window(name: str, used_pct: float, resets_at: int | None, seconds: int | None, now: float) -> dict[str, Any]:
    if resets_at is not None and resets_at <= now:  # the window has started over
        used_pct, resets_at = 0.0, None
    time_left = None
    if resets_at is not None and seconds:
        time_left = round(min(100.0, max(0.0, (resets_at - now) / seconds * 100)), 1)
    return {
        "name": name,
        "budget_left_pct": round(max(0.0, 100.0 - used_pct), 1),
        "time_left_pct": time_left,
        "used_pct": round(used_pct, 1),
        "resets_at": resets_at,
        "window_seconds": seconds,
    }


def claude_reset(text: str, zone: str, now: float) -> int | None:
    """'Dec 12, 2pm' or '7pm' in the given time zone, as the next such moment."""
    match = CLAUDE_TIME.match(text.strip())
    if not match:
        return None
    try:
        tz = ZoneInfo(zone)
    except Exception:
        return None
    hour = int(match["hour"]) % 12 + (12 if match["ampm"] == "pm" else 0)
    minute = int(match["minute"] or 0)
    today = datetime.fromtimestamp(now, tz)
    if match["month"]:
        month = datetime.strptime(match["month"], "%b").month
        moment = today.replace(month=month, day=int(match["day"]), hour=hour, minute=minute, second=0, microsecond=0)
        if moment.timestamp() < now - 86400:  # December's reading of a January date
            moment = moment.replace(year=moment.year + 1)
    else:
        moment = today.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if moment.timestamp() < now:
            moment += timedelta(days=1)
    return int(moment.timestamp())


def parse_claude_usage(text: str, now: float) -> list[dict[str, Any]]:
    windows = []
    for line in text.splitlines():
        match = CLAUDE_LINE.match(line.strip())
        if not match:
            continue
        label = match["label"].strip()
        if label.startswith("session"):
            name, seconds = "5h", 5 * 3600
        elif label.startswith("week"):
            scope = re.search(r"\((.+)\)", label)
            model = scope.group(1).lower() if scope else "all models"
            name = "week" if model == "all models" else "week_" + re.sub(r"[^a-z0-9]+", "_", model).strip("_")
            seconds = WEEK
        else:
            name, seconds = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_"), None
        windows.append(window(name, float(match["used"]), claude_reset(match["when"], match["tz"], now), seconds, now))
    return windows


def parse_codex_limits(result: dict[str, Any], now: float) -> tuple[str | None, list[dict[str, Any]]]:
    limits = result.get("rateLimits") or {}
    windows = []
    for key in ("primary", "secondary"):
        item = limits.get(key)
        if not isinstance(item, dict):
            continue
        minutes = item.get("windowDurationMins")
        seconds = int(minutes) * 60 if minutes else None
        name = "week" if seconds == WEEK else f"{seconds // 3600}h" if seconds and seconds % 3600 == 0 else key
        resets = item.get("resetsAt")
        windows.append(window(name, float(item.get("usedPercent") or 0), int(resets) if resets else None, seconds, now))
    return limits.get("planType"), windows


async def _run(argv: list[str], stdin: str, cwd: str, timeout: float) -> str:
    process = await asyncio.create_subprocess_exec(
        *argv, cwd=cwd, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL, start_new_session=True,
    )
    try:
        out, _ = await asyncio.wait_for(process.communicate(stdin.encode()), timeout)
    except (TimeoutError, asyncio.CancelledError):
        os.killpg(process.pid, signal.SIGKILL)  # the CLI and what it started
        await process.wait()
        raise
    if process.returncode != 0:
        raise RuntimeError(f"{argv[0]} exited with code {process.returncode}")
    return out.decode(errors="replace")


async def claude_quota(executable: str, cwd: str, timeout: float = 60) -> dict[str, Any]:
    try:
        out = await _run([executable, "-p", "--output-format", "json", "--no-session-persistence"], "/usage", cwd, timeout)
    finally:
        forget_project(cwd)
    text = str(json.loads(out).get("result") or "")
    windows = parse_claude_usage(text, time.time())
    if not windows:
        raise RuntimeError("Claude's /usage showed no plan windows (is it signed in with a subscription?)")
    return {"plan": None, "windows": windows}


async def codex_quota(executable: str, cwd: str, timeout: float = 60) -> dict[str, Any]:
    result = await codex_ask(executable, cwd, "account/rateLimits/read", timeout=timeout)
    plan, windows = parse_codex_limits(result, time.time())
    return {"plan": plan, "windows": windows}


class Quotas:
    """Asks each CLI on demand, reusing an answer for config.quota_cache_seconds."""

    def __init__(self, config: Config):
        self.config = config
        self.cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self.locks = {vendor: asyncio.Lock() for vendor in VENDORS}

    async def get(self, vendor: str, fresh: bool = False) -> dict[str, Any]:
        async with self.locks[vendor]:
            cached = self.cache.get(vendor)
            if cached and not fresh and time.time() - cached[0] < self.config.quota_cache_seconds:
                return cached[1]
            entry: dict[str, Any] = {"vendor": vendor, "checked_at": int(time.time())}
            self.config.tmp_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            query = QUERIES[vendor]
            try:
                entry.update(await query(self.config.executables[vendor], str(self.config.tmp_dir),
                                          self.config.quota_timeout_seconds), error=None)
            except Exception as exc:  # report it; never cache a failure
                entry.update(plan=None, windows=[], error=str(exc) or type(exc).__name__)
                return entry
            self.cache[vendor] = (time.time(), entry)
            return entry


QUERIES = {"claude": claude_quota, "codex": codex_quota}  # the CLIs that report their plan's windows
VENDORS = tuple(QUERIES)
