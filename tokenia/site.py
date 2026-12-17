"""The manual as a static page, for the project's website: `python -m tokenia.site OUT_DIR`.

It is rendered for a default install (built-in models, no providers, no tool groups), with no
machine behind it: nothing of the machine that builds it appears."""

from __future__ import annotations

import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from . import manual
from .config import DEFAULT_PORT, load_config

BASE_URL = f"http://127.0.0.1:{DEFAULT_PORT}"


def page() -> tuple[str, str]:
    """The manual, as Markdown and as HTML."""
    with tempfile.TemporaryDirectory() as folder:
        config = load_config(Path(folder) / "config.toml")  # no files: every default
    config = replace(config, root=Path.home() / ".local" / "share" / "tokenia")
    state = SimpleNamespace(
        config=config, published=True,
        registry=SimpleNamespace(resolved={m.id: m.model for m in config.models.values()}, problems={}),
        runs=SimpleNamespace(hub=None, runs={}), store=SimpleNamespace(list_sessions=lambda: []),
    )
    text = manual.render(state, BASE_URL)
    return text, manual.to_html(text, BASE_URL, live=False)


def main(argv: list[str]) -> int:
    out = Path(argv[0] if argv else "site")
    out.mkdir(parents=True, exist_ok=True)
    text, html = page()
    (out / "index.html").write_text(html)
    (out / "manual.md").write_text(text)
    print(f"wrote {out}/index.html and {out}/manual.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
