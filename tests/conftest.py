from __future__ import annotations

import json
import os
import stat
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tokenia.app import create_app
from tokenia.config import load_config

FAKE = Path(__file__).with_name("fake_agent.py")

OPENCODE_MODELS = """
[models.opencode-free]
model = "chat-free"
description = "OpenCode agent on chat-free"
context_tokens = 98304
output_tokens = 16384
input = ["text", "image"]

[models.opencode-local]
model = "chat-local"
description = "OpenCode agent on chat-local"
context_tokens = 65536
output_tokens = 16384
input = ["text", "image"]

[models.opencode-pro]
model = "chat-pro"
description = "OpenCode agent on chat-pro"
context_tokens = 262144
output_tokens = 32768
options = { reasoning = { effort = "high" } }

[models.opencode-flash]
model = "chat-flash"
description = "OpenCode agent on chat-flash"
context_tokens = 262144
output_tokens = 32768
options = { reasoning = { effort = "none" } }
input = ["text", "image"]
"""


def home_setup(folder: Path) -> Path:
    """A typical setup, beside folder/config.toml: a LAN and Tailscale allowed, four OpenCode
    models, and two providers (a chat model on the LAN, a local image server). Returns config.toml."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.toml").write_text('[server]\nhost = "0.0.0.0"\nallowed_clients = ["127.0.0.0/8", "::1/128", '
                                        '"192.168.1.0/24", "100.64.0.0/10", "fd7a:115c:a1e0::/48"]\n')
    (folder / "opencode.toml").write_text(OPENCODE_MODELS)
    (folder / "providers").mkdir(exist_ok=True)
    (folder / "providers" / "lan-chat.toml").write_text('base_url = "http://lan.example:65535/v1"\n'
                                                       '[models.chat-local]\nmodel = "chat"\n')
    (folder / "providers" / "local-images.toml").write_text('base_url = "http://127.0.0.1:9910/v1"\nlocal = true\n'
                                                    '[models.image-local]\ntype = "image"\nmodel = "qwen-image-2.1"\n')
    return folder / "config.toml"


@pytest.fixture(autouse=True)
def own_account(monkeypatch):
    """Test clients have no real socket: let local ones be this account's (tests of other accounts change it)."""
    monkeypatch.setattr("tokenia.peers.owner", lambda client, server: os.getuid())


@pytest.fixture(autouse=True)
def machine_name(monkeypatch):
    """Test clients call Tokenia by the name "testserver": let that be this machine's name."""
    monkeypatch.setattr("tokenia.config.socket.gethostname", lambda: "testserver")


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A Tokenia app whose CLIs are fake_agent.py (bwrap too), with data under tmp_path."""

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    executables = {}
    for vendor, name in (("claude", "claude"), ("codex", "codex"), ("cursor", "agent"), ("opencode", "opencode"),
                         ("bwrap", "bwrap")):
        script = bin_dir / name
        script.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" {vendor} "$@"\n')
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
        executables[vendor] = str(script)

    codex_home = tmp_path / "codex-home"
    codex_home.mkdir()
    (codex_home / "models_cache.json").write_text(json.dumps({"models": [
        {"slug": "gpt-6.2-sol", "visibility": "list"},
        {"slug": "gpt-6.10-sol", "visibility": "list"},
        {"slug": "gpt-7-sol", "visibility": "hide"},
        {"slug": "gpt-6-luna", "visibility": "list"},
        {"slug": "gpt-6.3-astra", "visibility": "list"},
        {"slug": "gpt-6.1-terra", "visibility": "list"},
    ]}))
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))  # the CLIs' own folders: ~/.claude, ~/.cursor
    (tmp_path / "home").mkdir()
    log = tmp_path / "calls.jsonl"
    log.touch()
    monkeypatch.setenv("FAKE_LOG", str(log))

    sandbox = executables.pop("bwrap")
    config = load_config(home_setup(tmp_path / "home-config"))
    config = replace(config, root=tmp_path / "data", executables=executables,
                     opencode=replace(config.opencode, sandbox=sandbox))
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (tmp_path / "extra").mkdir()

    class Env:
        def calls(self):
            return [json.loads(line) for line in log.read_text().splitlines()]

    e = Env()
    e.tmp, e.config, e.workspace = tmp_path, config, workspace
    with TestClient(create_app(config), client=("127.0.0.1", 50000)) as client:
        e.client = client
        yield e
