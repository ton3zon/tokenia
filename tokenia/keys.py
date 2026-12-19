"""API keys, one `name = "key"` line each, in ``~/.config/tokenia/keys.toml``.

``tokenia keys add <name>`` makes one and prints it; ``tokenia keys list`` shows the names.
A key is for another device, or another account on this machine (only Tokenia's own account
goes keyless). To revoke one, delete its line. Restart the service after either.
"""

from __future__ import annotations

import os
import re
import secrets
from pathlib import Path

from .config import CONFIG_DIR, load_keys

PATH = CONFIG_DIR / "keys.toml"
HEADER = """\
# Tokenia API keys, name = "key". Callers other than this machine send
#   Authorization: Bearer <key>
# Delete a line to revoke that device. Restart the service after editing:
#   tokenia restart
"""


def add(name: str, path: Path = PATH) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise SystemExit("a name is letters, digits, '-' and '_'")
    if name in load_keys(path).values():
        raise SystemExit(f"{name} already has a key; delete its line in {path} first to replace it")
    key = "tk-" + secrets.token_urlsafe(32)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    text = path.read_text() if path.exists() else HEADER
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as handle:
        handle.write(text + ("" if text.endswith("\n") else "\n") + f'{name} = "{key}"\n')
    os.chmod(path, 0o600)
    return key

