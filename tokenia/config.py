"""Configuration: built-in defaults, optionally overridden by a TOML file."""

from __future__ import annotations

import hmac
import ipaddress
import os
import socket
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

DEFAULT_PORT = 65535
# Data (database, logs, temporary files) and settings, where the XDG base directories put them.
DEFAULT_ROOT = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "tokenia"
CONFIG_DIR = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "tokenia"
# Who may call: this machine unless config.toml lists more (a LAN, Tailscale); only addresses in
# KEYLESS_CLIENTS skip the API key.
ALLOWED_CLIENTS = ["127.0.0.0/8", "::1/128"]
KEYLESS_CLIENTS = ["127.0.0.0/8", "::1/128"]
OPEN_PATHS = frozenset({"/help", "/help.md", "/health"})  # no key needed, from any allowed client
VENDORS = ("claude", "codex", "cursor", "opencode")
DEFAULT_EXECUTABLES = {"claude": "claude", "codex": "codex", "cursor": "agent", "opencode": "opencode"}
# What each platform's own file (<vendor>.toml beside config.toml) may set, besides
# `executable` and `[models.<id>]` tables.
PLATFORM_KEYS = {"claude": {"internals"}, "codex": {"internals"}, "cursor": {"internals"},
                 "opencode": {"base_url", "sandbox", "instructions", "env", "settings"}}
# Features that rest on a CLI's private files, which it doesn't document and may change in any
# version: each is on unless its <vendor>.toml [internals] table sets it to false.
INTERNALS = {"claude": ("history", "terminal", "erase", "import"),
             "codex": ("history", "terminal", "context", "import"),
             "cursor": ("history", "terminal", "erase", "import"),
             "opencode": ()}


@dataclass(frozen=True)
class ModelConfig:
    id: str
    vendor: str
    # A CLI alias ("opus"), an exact model id ("composer-2.5"), or a version
    # pattern ("gpt-*-sol") that resolves to the newest matching model.
    model: str
    effort: str | None
    description: str
    # OpenCode only: the window OpenCode assumes (it compacts below it), the reply limit,
    # and options sent with every request (e.g. chat_template_kwargs).
    context_tokens: int | None = None
    output_tokens: int | None = None
    options: dict[str, Any] = field(default_factory=dict)
    input: tuple[str, ...] = ("text",)  # what OpenCode may send the model: text, image, ...


DEFAULT_MODELS: dict[str, ModelConfig] = {
    m.id: m
    for m in (
        # Each CLI's tiers: -max the strongest, the plain name the everyday one, -flash the fast, cheap one.
        ModelConfig("claude-max", "claude", "fable", "high", "Claude Code agent: newest Fable"),
        ModelConfig("claude", "claude", "opus", "high", "Claude Code agent: newest Opus"),
        ModelConfig("claude-flash", "claude", "haiku", "high", "Claude Code agent: newest Haiku"),
        ModelConfig("codex-max", "codex", "gpt-*-astra", "high", "Codex agent: newest Astra"),
        ModelConfig("codex", "codex", "gpt-*-sol", "high", "Codex agent: newest Sol"),
        ModelConfig("codex-flash", "codex", "gpt-*-luna", "high", "Codex agent: newest Luna"),
        ModelConfig("cursor", "cursor", "grok-*-high", None, "Cursor agent: newest Grok"),
        ModelConfig("cursor-flash", "cursor", "composer-2.5", None, "Cursor agent: Composer 2.5"),
        # OpenCode models name a chat model of a provider: they are set in opencode.toml.
    )
}


@dataclass(frozen=True)
class OpenCodeConfig:
    """How Tokenia runs OpenCode (``opencode.toml``)."""

    base_url: str  # the chat API OpenCode calls: Tokenia itself
    sandbox: str  # bwrap executable, used unless extra_access is yolo
    instructions: str  # added to every run's instructions
    env: dict[str, str]  # extra environment, e.g. OPENCODE_FLAGS
    settings: dict[str, Any]  # merged into OpenCode's own config (mcp, permission, ...)


@dataclass(frozen=True)
class ServiceModel:
    """A model at a provider: any API in OpenAI's format, remote or on this machine."""

    id: str
    type: str  # chat | image | video | audio
    provider: str  # its file's name: providers/<provider>.toml
    model: str  # the provider's model name
    base_url: str
    api_key: str | None  # sent as a Bearer token
    description: str
    body: dict[str, Any] = field(default_factory=dict)  # merged into every JSON request (e.g. a privacy flag)
    local: bool = False  # a model server on this machine: its status, load/unload, LoRAs and manual show here
    timeout: float | None = None  # seconds for one request; else [services]' timeout for its type
    label: str = ""  # the provider's name in messages

    @property
    def who(self) -> str:
        return self.label or self.provider


SERVICE_TYPES = ("chat", "image", "video", "audio")
PROVIDER_KEYS = {"name", "enabled", "base_url", "api_key", "local", "timeout_seconds", "body", "models"}


def load_providers(folder: Path) -> dict[str, ServiceModel]:
    """One file per provider in ``folder`` (``providers/<name>.toml``): its ``base_url`` (an
    OpenAI-compatible API), an optional ``api_key``, and one ``[models.<id>]`` table per model
    (``type``, ``model``, ``description``)."""

    services: dict[str, ServiceModel] = {}
    for path in sorted(folder.glob("*.toml")) if folder.is_dir() else []:
        where = f"providers/{path.name}"
        raw = _read(path)
        unknown = set(raw) - PROVIDER_KEYS
        if unknown:
            raise ValueError(f"{where}: unknown setting {', '.join(sorted(unknown))}")
        api_key = str(raw.get("api_key") or "").strip()
        if raw.get("enabled", True) is False:
            continue
        base_url = str(raw.get("base_url") or "").rstrip("/")
        if not base_url.startswith(("http://", "https://")):
            raise ValueError(f"{where}: base_url must be an http(s) URL, the API's /v1 or equivalent")
        local = raw.get("local", False)
        if not isinstance(local, bool):
            raise ValueError(f"{where}: local must be true or false")
        timeout = raw.get("timeout_seconds")
        timeout = float(_positive(timeout, f"{where}: timeout_seconds")) if timeout is not None else None
        body = _table(raw, "body")
        label = str(raw.get("name") or path.stem)
        for model_id, table in _table(raw, "models").items():
            if not isinstance(table, dict) or not table.get("model"):
                raise ValueError(f"{where}: models.{model_id} needs a model (the provider's name for it)")
            if set(table) - {"type", "model", "description"}:
                raise ValueError(f"{where}: unknown setting models.{model_id}.{sorted(set(table) - {'type', 'model', 'description'})[0]}")
            kind = table.get("type", "chat")
            if kind not in SERVICE_TYPES:
                raise ValueError(f"{where}: models.{model_id}.type must be one of {', '.join(SERVICE_TYPES)}")
            if model_id in services:
                raise ValueError(f"{where}: models.{model_id} is already in providers/{services[model_id].provider}.toml")
            model = str(table["model"])
            services[model_id] = ServiceModel(model_id, kind, path.stem, model, base_url, api_key or None,
                                              str(table.get("description") or f"{label}: {model}"), dict(body),
                                              local, timeout, label)
    return services


# What config.toml may set, by section.
KNOWN = {
    "server": {"host", "port", "allowed_clients", "keyless_clients", "keyless_other_users", "hostnames"},
    "storage": {"root", "result_ttl_hours", "record_ttl_days", "purge_minutes", "log_max_mb", "log_files"},
    "agents": {"timeout_seconds", "max_concurrent", "quota_cache_seconds", "quota_timeout_seconds", "live_minutes",
               "model_refresh_hours", "command_timeout_seconds", "background_grace_seconds", "max_instructions"},
    "services": {"chat_timeout_seconds", "image_timeout_seconds", "audio_timeout_seconds", "video_timeout_seconds"},
}
MODALITIES = ("text", "image", "audio", "video", "pdf")


@dataclass(frozen=True)
class SearchTool:
    """The built-in search group: web_search over a SearXNG instance."""

    searxng: str
    results: int = 8
    max_results: int = 20
    timeout_seconds: float = 20.0


@dataclass(frozen=True)
class MediaTool:
    """A built-in group that makes files (image, ...): the models it may use (the first is the
    default) and the folder, in the run's workspace, its files go to."""

    models: tuple[str, ...]
    folder: str = "media"


@dataclass(frozen=True)
class ToolsConfig:
    """MCP tool servers (``mcp.toml``): Tokenia's own groups, served at /mcp/<group>; the
    user's own servers; and which runs get which."""

    search: SearchTool | None = None
    image: MediaTool | None = None
    audio: MediaTool | None = None
    vision: MediaTool | None = None
    video: MediaTool | None = None
    servers: dict[str, dict[str, Any]] = field(default_factory=dict)  # name -> {url, headers, timeout}
    attach: dict[str, tuple[str, ...]] = field(default_factory=dict)  # "default", a vendor or a model id -> names
    # Servers that act as one identity (a Telegram account, a mailbox): meant for one session at a
    # time. Tokenia only reports it (GET /v1/tools); callers decide what to do with it.
    exclusive: frozenset[str] = frozenset()
    path: Path | None = field(default=None, compare=False)  # the mcp.toml it came from (read again when it changes)

    @property
    def builtin(self) -> tuple[str, ...]:
        return tuple(name for name in BUILTIN_TOOLS if getattr(self, name) is not None)

    def for_run(self, model_id: str, vendor: str) -> tuple[str, ...]:
        """The tool servers a run gets: its model's list, else its platform's, else the default."""
        for key in (model_id, vendor, "default"):
            if key in self.attach:
                return self.attach[key]
        return ()


BUILTIN_TOOLS = ("search", "image", "video", "audio", "vision")


def _media(builtin: dict[str, Any], name: str, kind: str, services: dict[str, ServiceModel]) -> MediaTool | None:
    table = _table(builtin, name)
    if set(table) - {"enabled", "models", "folder"}:
        raise ValueError(f"mcp.toml: unknown setting builtin.{name}.{sorted(set(table) - {'enabled', 'models', 'folder'})[0]}")
    if not table.get("enabled", name in builtin):
        return None
    listed = table.get("models", [])
    if not isinstance(listed, list):
        raise ValueError(f"mcp.toml: builtin.{name}.models must be a list of {kind} model ids")
    wrong = [m for m in listed if m in services and services[m].type != kind]
    if wrong:
        raise ValueError(f"mcp.toml: builtin.{name}.models: {', '.join(wrong)} is not a {kind} model")
    found = tuple(m for m in listed if m in services)  # one not configured (no key, turned off) drops out
    folder = str(table.get("folder", "media"))
    if not folder or Path(folder).is_absolute() or ".." in Path(folder).parts:
        raise ValueError(f"mcp.toml: builtin.{name}.folder must be a folder inside the workspace, like \"media\"")
    return MediaTool(found, folder) if found else None


def load_tools(path: Path, vendors: set[str], models: set[str],
               services: dict[str, ServiceModel] | None = None) -> ToolsConfig:
    """``mcp.toml``: [builtin.<group>], [servers.<name>] and [attach]."""
    raw = _read(path)
    unknown = set(raw) - {"builtin", "servers", "attach"}
    if unknown:
        raise ValueError(f"mcp.toml: unknown section {', '.join(sorted(unknown))}")
    builtin = _table(raw, "builtin")
    if set(builtin) - set(BUILTIN_TOOLS):
        raise ValueError(f"mcp.toml: unknown built-in group {', '.join(sorted(set(builtin) - set(BUILTIN_TOOLS)))}; "
                         f"there are {', '.join(BUILTIN_TOOLS)}")
    search, s = None, _table(builtin, "search")
    if set(s) - {"enabled", "searxng", "results", "max_results", "timeout_seconds"}:
        raise ValueError(f"mcp.toml: unknown setting builtin.search.{sorted(set(s) - {'enabled', 'searxng', 'results', 'max_results', 'timeout_seconds'})[0]}")
    if s.get("searxng") and s.get("enabled", True):
        search = SearchTool(
            searxng=str(s["searxng"]).rstrip("/"),
            results=_count(s.get("results", 8), "builtin.search.results"),
            max_results=_count(s.get("max_results", 20), "builtin.search.max_results"),
            timeout_seconds=float(_positive(s.get("timeout_seconds", 20), "builtin.search.timeout_seconds")),
        )
    servers = {}
    for name, server in _table(raw, "servers").items():
        if not isinstance(server, dict) or not isinstance(server.get("url"), str):
            raise ValueError(f"mcp.toml: servers.{name} needs a url (an MCP server over streamable HTTP)")
        if name in BUILTIN_TOOLS:
            raise ValueError(f"mcp.toml: servers.{name}: {name} is a built-in group's name; pick another")
        if set(server) - {"url", "headers", "timeout", "exclusive"}:
            raise ValueError(f"mcp.toml: unknown setting servers.{name}.{sorted(set(server) - {'url', 'headers', 'timeout', 'exclusive'})[0]}")
        if not isinstance(server.get("exclusive", False), bool):
            raise ValueError(f"mcp.toml: servers.{name}.exclusive must be true or false")
        if not isinstance(server.get("headers", {}), dict):
            raise ValueError(f"mcp.toml: servers.{name}.headers must be a table of header = \"value\"")
        timeout = server.get("timeout")
        if timeout is not None:
            _positive(timeout, f"mcp.toml: servers.{name}.timeout")
        servers[name] = {"url": server["url"], "headers": {str(k): str(v) for k, v in server.get("headers", {}).items()},
                         **({"timeout": float(timeout)} if timeout else {})}
    image = _media(builtin, "image", "image", services or {})
    audio = _media(builtin, "audio", "audio", services or {})
    vision = _media(builtin, "vision", "chat", services or {})
    video = _media(builtin, "video", "video", services or {})
    exclusive = frozenset(name for name, server in _table(raw, "servers").items() if server.get("exclusive"))
    tools = ToolsConfig(search=search, image=image, audio=audio, vision=vision, video=video, servers=servers,
                        exclusive=exclusive)
    attach = {}
    for key, names in _table(raw, "attach").items():
        if key != "default" and key not in vendors and key not in models:
            raise ValueError(f"mcp.toml: attach.{key} is not default, an agent platform or an agent model")
        if not isinstance(names, list):
            raise ValueError(f"mcp.toml: attach.{key} must be a list of tool server names")
        missing = [n for n in names if n not in servers and n not in BUILTIN_TOOLS]
        if missing:
            raise ValueError(f"mcp.toml: attach.{key}: no tool server {', '.join(missing)}")
        shared = [n for n in names if n in exclusive]
        if shared:
            raise ValueError(f"mcp.toml: attach.{key}: {', '.join(shared)} is exclusive (one session at a time): "
                             "name it in a session's tools instead")
        attach[key] = tuple(n for n in names if n in servers or n in tools.builtin)  # a group switched off drops out
    return replace(tools, attach=attach, path=path)


@dataclass(frozen=True)
class Config:
    host: str
    port: int
    allowed_clients: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]
    keyless_clients: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]
    api_keys: dict[str, str]  # key -> device name, from keys.toml
    root: Path
    result_ttl_seconds: int
    record_ttl_seconds: int  # a response's record (metadata), then deleted
    agent_timeout_seconds: float
    max_concurrent_runs: int
    executables: dict[str, str]
    models: dict[str, ModelConfig]
    services: dict[str, ServiceModel]
    internals_off: dict[str, frozenset[str]] = field(default_factory=dict)  # <vendor>.toml [internals] set to false
    opencode: OpenCodeConfig = OpenCodeConfig(f"http://127.0.0.1:{DEFAULT_PORT}/v1", "bwrap", "", {"OPENCODE_FLAGS": "todo"}, {})
    quota_cache_seconds: float = 60.0
    quota_timeout_seconds: float = 60.0  # for a CLI to report its quota
    purge_seconds: float = 600.0  # how often expired results and records are deleted
    log_max_bytes: int = 10 * 1024**2  # the log rotates at this size
    log_files: int = 5  # rotated logs kept
    live_seconds: float = 600.0  # a finished response stays in memory (activity, replies, still_running)
    model_refresh_seconds: float = 6 * 3600.0  # agent model patterns are resolved again
    command_timeout_seconds: float = 120.0  # short CLI commands: export, import, delete, a new conversation
    background_grace_seconds: float = 120.0  # Claude, to take up background work that ended
    max_instructions: int = 100_000  # characters: instructions (inline or a file), a message mid-turn
    chat_timeout_seconds: float = 900.0  # a provider's chat answer
    image_timeout_seconds: float = 300.0  # a provider's image
    audio_timeout_seconds: float = 300.0  # a provider's audio
    video_timeout_seconds: float = 120.0  # a provider's answer about a video job (not the video itself)
    tools: ToolsConfig = field(default_factory=ToolsConfig)
    hostnames: frozenset[str] = frozenset()  # names other than IPs, localhost and this machine's that callers use
    keyless_other_users: bool = False  # True: other accounts on this machine need no key either

    @property
    def db_path(self) -> Path:
        return self.root / "tokenia.db"

    @property
    def log_dir(self) -> Path:
        return self.root / "log"

    @property
    def tmp_dir(self) -> Path:
        return self.root / "tmp"

    def client_allowed(self, host: str | None) -> bool:
        return _within(host, self.allowed_clients)

    def host_allowed(self, value: str) -> bool:
        """The Host a request names: an IP address, localhost, this machine's name, or one of
        server.hostnames. Any other name may be a web page's own domain pointed at this
        machine (DNS rebinding)."""
        name = value.lower()
        if name.startswith("["):
            return True  # an IPv6 address
        name = name.rsplit(":", 1)[0] if name.count(":") == 1 else name
        try:
            ipaddress.ip_address(name)
            return True
        except ValueError:
            pass
        machine = socket.gethostname().lower()
        return name in ("", "localhost", machine, f"{machine}.local") or name.endswith(".localhost") \
            or name in self.hostnames

    def needs_key(self, host: str | None) -> bool:
        return not _within(host, self.keyless_clients)

    def key_name(self, key: str) -> str | None:
        """The device a key belongs to; every key is compared, in constant time."""

        found = None
        for known, name in self.api_keys.items():
            if hmac.compare_digest(known.encode(), key.encode()):
                found = name
        return found


def _within(host: str | None, networks: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]) -> bool:
    if not host:
        return False
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    return any(address in network for network in networks)


def load_keys(path: Path) -> dict[str, str]:
    """API keys from ``keys.toml``: one ``name = "key"`` line per device. Returns key -> name."""

    if not path.exists():
        return {}
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    keys: dict[str, str] = {}
    for name, key in raw.items():
        if not isinstance(key, str) or len(key) < 20:
            raise ValueError(f"{path.name}: the key for {name!r} must be a string of at least 20 characters")
        if key in keys:
            raise ValueError(f"{path.name}: {name!r} and {keys[key]!r} have the same key")
        keys[key] = str(name)
    return keys


def _table(raw: dict[str, Any], name: str) -> dict[str, Any]:
    value = raw.get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"[{name}] must be a table")
    return value


def local_url(host: str, port: int) -> str:
    """Where this machine reaches Tokenia: loopback when it listens everywhere, else its address."""
    host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    return f"http://{'[' + host + ']' if ':' in host else host}:{port}"


def _switch(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false")
    return value


def _positive(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"{name} must be a positive number")
    return value


def _count(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a whole number, at least 1")
    return value


def _read(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("rb") as handle:
        return tomllib.load(handle)


MODEL_KEYS = {"vendor", "enabled", "model", "effort", "context_tokens", "output_tokens", "options", "input",
              "description"}


def _models(vendor: str, tables: dict[str, Any], models: dict[str, ModelConfig]) -> None:
    """Apply one platform file's ``[models.<id>]`` tables to ``models``."""

    where = f"{vendor}.toml: models"
    for model_id, table in tables.items():
        if not isinstance(table, dict):
            raise ValueError(f"{where}.{model_id} must be a table")
        unknown = set(table) - MODEL_KEYS
        if unknown:
            raise ValueError(f"{where}.{model_id}: unknown setting {sorted(unknown)[0]}")
        base = models.get(model_id)
        if base and base.vendor != vendor:
            raise ValueError(f"{where}.{model_id} is a {base.vendor} model: set it in {base.vendor}.toml")
        if table.get("vendor", vendor) != vendor:
            raise ValueError(f"{where}.{model_id}: a model in {vendor}.toml runs on {vendor}")
        if table.get("enabled") is False:
            models.pop(model_id, None)
            continue
        model = str(table.get("model", base.model if base else ""))
        if not model:
            raise ValueError(f"{where}.{model_id}.model is required")
        effort = table.get("effort", base.effort if base else None)
        tokens = {}
        for name in ("context_tokens", "output_tokens"):
            value = table.get(name, getattr(base, name) if base else None)
            tokens[name] = int(_positive(value, f"{where}.{model_id}.{name}")) if value is not None else None
        if vendor == "opencode" and tokens["context_tokens"] is None:
            raise ValueError(f"{where}.{model_id}.context_tokens is required for OpenCode models")
        options = table.get("options", base.options if base else {})
        if not isinstance(options, dict):
            raise ValueError(f"{where}.{model_id}.options must be a table")
        given = table.get("input", list(base.input) if base else ["text"])
        if not isinstance(given, list) or "text" not in given or not set(given) <= set(MODALITIES):
            raise ValueError(f"{where}.{model_id}.input must list \"text\" and any of {', '.join(MODALITIES[1:])}")
        models[model_id] = ModelConfig(
            id=model_id,
            vendor=vendor,
            model=model,
            effort=str(effort) if effort else None,
            description=str(table.get("description", base.description if base else "")),
            options=dict(options),
            input=tuple(dict.fromkeys(given)),
            **tokens,
        )


def load_config(path: Path | None = None, port: int | None = None) -> Config:
    """Load config from ``path`` (default ``~/.config/tokenia/config.toml``), and beside it:
    one file per agent platform (``opencode.toml``, ``claude.toml``, ...: its settings and
    models) and, in ``providers/``, one per model provider (its URL, key and models).

    A missing file means all defaults. ``port`` overrides server.port (and so the address
    OpenCode calls).
    """

    path = path or CONFIG_DIR / "config.toml"
    raw = _read(path)
    for section, value in raw.items():
        if section not in KNOWN:
            raise ValueError(f"{path.name}: unknown section [{section}]")
        unknown = set(value) - KNOWN[section] if isinstance(value, dict) else set()
        if unknown:
            raise ValueError(f"{path.name}: unknown setting {', '.join(f'{section}.{k}' for k in sorted(unknown))}")

    server = _table(raw, "server")
    storage = _table(raw, "storage")
    agents = _table(raw, "agents")

    port = port or server.get("port", DEFAULT_PORT)
    if not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError("server.port must be an integer between 1 and 65535")
    def networks(name: str, default: list[str]) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
        return tuple(ipaddress.ip_network(str(item), strict=False) for item in server.get(name, default))

    allowed = networks("allowed_clients", ALLOWED_CLIENTS)
    keyless = networks("keyless_clients", KEYLESS_CLIENTS)

    executables = dict(DEFAULT_EXECUTABLES)
    models = dict(DEFAULT_MODELS)
    internals_off: dict[str, frozenset[str]] = {}
    platforms = {vendor: _read(path.parent / f"{vendor}.toml") for vendor in VENDORS}
    for vendor, table in platforms.items():
        unknown = set(table) - PLATFORM_KEYS[vendor] - {"executable", "models"}
        if unknown:
            raise ValueError(f"{vendor}.toml: unknown setting {', '.join(sorted(unknown))}")
        if "executable" in table:
            executables[vendor] = str(table["executable"])
        switches = _table(table, "internals")
        for key, value in switches.items():
            if key not in INTERNALS[vendor]:
                raise ValueError(f"{vendor}.toml: unknown setting internals.{key}")
            if not isinstance(value, bool):
                raise ValueError(f"{vendor}.toml: internals.{key} must be true or false")
        internals_off[vendor] = frozenset(k for k, v in switches.items() if not v)
        _models(vendor, _table(table, "models"), models)
    oc = platforms["opencode"]
    for name in ("env", "settings"):
        if not isinstance(oc.get(name, {}), dict):
            raise ValueError(f"opencode.toml: {name} must be a table")
    opencode = OpenCodeConfig(
        base_url=str(oc.get("base_url", local_url(str(server.get("host", "127.0.0.1")), port) + "/v1")).rstrip("/"),
        sandbox=str(oc.get("sandbox", "bwrap")),
        instructions=str(oc.get("instructions", "")),
        env={str(k): str(v) for k, v in oc.get("env", {"OPENCODE_FLAGS": "todo"}).items()},
        settings=dict(oc.get("settings", {})),
    )

    services = load_providers(path.parent / "providers")
    providers = _table(raw, "services")

    shared = sorted(set(models) & set(services))
    if shared:
        raise ValueError(f"{', '.join(shared)}: both an agent model and a provider's model; rename one")
    root = Path(os.path.expanduser(str(storage.get("root", DEFAULT_ROOT)))).resolve()
    return Config(
        host=str(server.get("host", "127.0.0.1")),
        hostnames=frozenset(str(name).lower() for name in server.get("hostnames", [])),
        keyless_other_users=_switch(server.get("keyless_other_users", False), "server.keyless_other_users"),
        port=port,
        allowed_clients=allowed,
        keyless_clients=keyless,
        api_keys=load_keys(path.parent / "keys.toml"),
        root=root,
        result_ttl_seconds=int(_positive(storage.get("result_ttl_hours", 24), "storage.result_ttl_hours") * 3600),
        record_ttl_seconds=int(_positive(storage.get("record_ttl_days", 30), "storage.record_ttl_days") * 86400),
        agent_timeout_seconds=float(_positive(agents.get("timeout_seconds", 86400), "agents.timeout_seconds")),
        max_concurrent_runs=_count(agents.get("max_concurrent", 8), "agents.max_concurrent"),
        executables=executables,
        internals_off=internals_off,
        models=models,
        services=services,
        opencode=opencode,
        tools=load_tools(path.parent / "mcp.toml", set(VENDORS), set(models), services),
        quota_cache_seconds=float(_positive(agents.get("quota_cache_seconds", 60), "agents.quota_cache_seconds")),
        quota_timeout_seconds=float(_positive(agents.get("quota_timeout_seconds", 60), "agents.quota_timeout_seconds")),
        purge_seconds=float(_positive(storage.get("purge_minutes", 10), "storage.purge_minutes")) * 60,
        log_max_bytes=int(_positive(storage.get("log_max_mb", 10), "storage.log_max_mb") * 1024**2),
        log_files=_count(storage.get("log_files", 5), "storage.log_files"),
        live_seconds=float(_positive(agents.get("live_minutes", 10), "agents.live_minutes")) * 60,
        model_refresh_seconds=float(_positive(agents.get("model_refresh_hours", 6), "agents.model_refresh_hours")) * 3600,
        command_timeout_seconds=float(_positive(agents.get("command_timeout_seconds", 120), "agents.command_timeout_seconds")),
        background_grace_seconds=float(_positive(agents.get("background_grace_seconds", 120),
                                                  "agents.background_grace_seconds")),
        max_instructions=_count(agents.get("max_instructions", 100_000), "agents.max_instructions"),
        chat_timeout_seconds=float(_positive(providers.get("chat_timeout_seconds", 900), "services.chat_timeout_seconds")),
        image_timeout_seconds=float(_positive(providers.get("image_timeout_seconds", 300), "services.image_timeout_seconds")),
        audio_timeout_seconds=float(_positive(providers.get("audio_timeout_seconds", 300), "services.audio_timeout_seconds")),
        video_timeout_seconds=float(_positive(providers.get("video_timeout_seconds", 120), "services.video_timeout_seconds")),
    )
