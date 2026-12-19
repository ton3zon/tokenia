"""The project's website: `python -m tokenia.site OUT_DIR` writes a short front page
(index.html) and the manual (manual/index.html, and manual.md).

The manual is rendered from the code for a default install (built-in models, no providers, no
tool groups), with no machine behind it: nothing of the machine that builds it appears."""

from __future__ import annotations

import html
import re
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import markdown

from . import manual
from .config import DEFAULT_PORT, load_config

BASE_URL = f"http://127.0.0.1:{DEFAULT_PORT}"
REPO = "https://github.com/ton3zon/tokenia"

BRIEF = f"""\
# Tokenia

**One OpenAI-compatible API for the coding agents on your machine (Claude Code, Codex, Cursor
and OpenCode) and for the model providers you use.**

Call an agent like a model: `"model": "claude"` runs Claude Code headless in a workspace you name,
on your own CLI login and plan. Any OpenAI SDK or plain HTTP works.

```python
from openai import OpenAI
client = OpenAI(base_url="{BASE_URL}/v1", api_key="local")   # no key on this machine

r = client.chat.completions.create(model="claude",
        messages=[{{"role": "user", "content": "List the TODOs in this repo"}}],
        extra_body={{"workspace": "/home/me/project"}})
print(r.choices[0].message.content)
```

## What it does

- **Agents as models:** `claude`, `codex` (each also as `-max`, the strongest, and `-flash`, the fast one), `cursor`,
  and OpenCode on any chat model you configure, as headless calls.
- **Sessions:** persistent conversations with a workspace, instructions, MCP servers and tools.
  Turns run in the background, stream, take messages mid-turn, compact or cancel; `tokenia open`
  continues a session in the CLI itself.
- **Providers:** any OpenAI-compatible API (chat, images, speech, video), remote or local, one small
  file each; requests pass through as they are.
- **Tools:** built-in MCP groups (web search, images, speech, video, vision) and your own MCP
  servers, attached to agent runs.
- **Quota:** what is left of your Claude and Codex plans' usage windows.
- **Private by default:** listens on localhost only; prompts and answers are never logged.

## How it runs the agents

Tokenia doesn't reimplement or imitate any agent: it runs the official CLIs you installed
(`claude`, `codex`, `agent`, `opencode`), the way you would run them yourself.

- **Sign-in stays with each CLI.** You log in with the CLI itself; Tokenia never reads, stores
  or passes on its credentials.
- **Usage is your own.** Turns count against your own plan or account, and each CLI applies its
  own limits. Tokenia's quota figures come from what the CLIs report (Claude Code's `/usage`,
  Codex's rate-limit query).
- **Provider models** are called with the API keys you put in their files.

Each service's terms still apply to how you use it: an API key that lets other people run agents
gives them the use of your plan.

## Install

Linux with systemd, Python 3.11+, and the agent CLIs you want, installed and logged in.

```sh
pipx install git+{REPO}
tokenia install        # config templates, and the service (starts at login)
tokenia status
```

## Read on

- [The manual](manual/): every route, field and setting (a running Tokenia serves it at `/help`,
  for your own setup).
- [The source]({REPO}): README, configuration, development. Apache-2.0.
"""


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


def front() -> str:
    """The front page, in the manual's style."""
    style = re.search(r"<style>.*?</style>", manual.PAGE, flags=re.S)
    body = markdown.markdown(BRIEF, extensions=["fenced_code"])
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tokenia</title>
<meta name="description" content="One OpenAI-compatible API for the coding agents on your machine and your model providers">
{style.group(0) if style else ""}
<style>.front {{ max-width: 860px; margin: 0 auto; padding: 24px; }} header a {{ margin-left: 16px; }}</style>
</head>
<body>
<header><span class="brand">Tokenia</span><a href="manual/">Manual</a><a href="{html.escape(REPO)}">GitHub</a></header>
<main class="front">
{body}
</main>
</body>
</html>
"""


def main(argv: list[str]) -> int:
    out = Path(argv[0] if argv else "site")
    (out / "manual").mkdir(parents=True, exist_ok=True)
    text, page_html = page()
    (out / "index.html").write_text(front())
    (out / "manual" / "index.html").write_text(page_html)
    (out / "manual.md").write_text(text)
    print(f"wrote {out}/index.html, {out}/manual/index.html and {out}/manual.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
