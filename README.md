# Tokenia

One OpenAI-compatible API for the coding agents on your machine, **Claude Code, Codex, Cursor
and OpenCode**, and for the model providers you use.

- **Agents as models:** `POST /v1/chat/completions` or `/v1/responses` with `"model": "claude"`
  runs Claude Code headless in a workspace you name. `codex` and `cursor` work the same way. Claude
  Code and Codex come in three tiers (`-max` the strongest, the plain name the everyday one,
  `-flash` the fast, cheap one); Cursor has a `-flash` too, and OpenCode runs on any chat model you
  configure. It uses your existing CLI logins and plans.
- **Sessions:** persistent conversations with a workspace, extra folders the agent may use, instructions,
  MCP servers and tools. Turns can run in the background, be streamed, steered mid-turn, compacted or
  cancelled. `tokenia open` continues a session in the CLI itself.
- **Providers:** any OpenAI-compatible API (chat, images, speech, video), remote or local, one
  small file each. Requests pass through as they are, provider-specific fields included.
- **Tools:** built-in MCP tool groups (web search via SearXNG, images, speech, video, vision)
  plus your own MCP servers, attached to agent runs by config, per session or per call.
- **Quota:** how much of your Claude and Codex plans' usage windows is left.
- **Private by default:** listens on localhost only; prompts and responses are never logged.

**Manual:** <https://ton3zon.github.io/tokenia/manual/>, every route, field and setting. A running
Tokenia serves the same manual at <http://127.0.0.1:65535/help> (a page in a browser, Markdown
otherwise), for your own models, providers and settings.

## Requirements

- Linux with systemd (the service is a systemd user unit) and Python 3.11+.
- The agent CLIs you want, installed and logged in: `claude`, `codex`, `agent` (Cursor),
  `opencode`. Tokenia finds them on `PATH` (the service keeps the `PATH` of the shell that ran
  `tokenia install`); a missing one only makes its models unavailable.
- For OpenCode: `bwrap` (bubblewrap), which sandboxes it unless a call asks for full access.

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

```sh
pipx install git+https://github.com/ton3zon/tokenia
tokenia install        # config templates, and the service (starts at login)
tokenia status
```

From a checkout: `pipx install -e .`, or in a virtual environment of your own
(`python3 -m venv .venv && .venv/bin/pip install -e .`, then `.venv/bin/tokenia install`).

The service is a systemd user unit: it runs while you are logged in. To keep it running without
a login (a machine serving other devices), run `loginctl enable-linger $USER` once.

```sh
tokenia restart                    # after editing the config; waits for running turns (--force)
tokenia start | stop | logs -f
tokenia run                        # in the foreground, instead of the service (one Tokenia per data folder)
tokenia sessions                   # list sessions; tokenia open <session> continues one in its CLI
tokenia import claude:<id>         # make a session of a conversation you had in the CLI
tokenia selftest [cli …]           # after a CLI update: does what Tokenia relies on still work?
tokenia keys add <name>            # an API key for another device or account (then tokenia restart)
tokenia uninstall                  # removes the command and service, keeps config and data
```

## First calls

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:65535/v1", api_key="local")  # no key for your own account

# A headless agent run in a workspace
r = client.chat.completions.create(model="claude-flash",
        messages=[{"role": "user", "content": "List the TODOs in this repo"}],
        extra_body={"workspace": "/home/me/project"})
print(r.choices[0].message.content)

# A session: turns that continue one conversation
import httpx
s = httpx.post("http://127.0.0.1:65535/v1/sessions",
               json={"vendor": "codex", "name": "parser", "workspace": "/home/me/project"}).json()
r = client.responses.create(model="codex", input="Add a test for the parser",
                            extra_body={"conversation": "parser"})
print(r.output_text)
```

## Configuration

Everything is optional and lives in `~/.config/tokenia/` (`tokenia install` writes every file
with each setting commented and its default; an unknown setting is an error):

| file | what |
|---|---|
| `config.toml` | server (host, port, who may call), storage, limits and timeouts |
| `claude.toml`, `codex.toml`, `cursor.toml`, `opencode.toml` | each agent platform: executable, settings, its models |
| `providers/<name>.toml` | one model provider each |
| `mcp.toml` | tool groups, your MCP servers, which runs get which (your servers and attachments are read again on change; built-in groups at restart) |
| `keys.toml` | API keys for other devices and other accounts on this machine, one `name = "key"` line each |

A provider:

```toml
# ~/.config/tokenia/providers/openrouter.toml
base_url = "https://openrouter.ai/api/v1"
api_key = "sk-or-..."

[models.chat-fast]
type = "chat"                      # chat, image, audio or video
model = "deepseek/deepseek-chat"   # the provider's name for it
```

An OpenCode agent on it:

```toml
# ~/.config/tokenia/opencode.toml
[models.opencode-fast]
model = "chat-fast"
context_tokens = 131072
```

A provider whose API is not OpenAI-compatible can be put behind a small adapter that is. Tokenia
passes every field through, so the adapter can offer the provider's own options as extra fields.

**Other devices:** set `host = "0.0.0.0"` and list their networks in `allowed_clients`
(`config.toml`). Every caller except your own account on this machine then needs an API key
(`Authorization: Bearer <key>`); `/help` and `/health` are open. A name they reach this machine by
(other than its own hostname, e.g. a Tailscale MagicDNS name) goes in `hostnames`.

**Security:** an agent run can do whatever its CLI can as your user, and `extra_access: "yolo"`
lifts the CLIs' sandboxes, so **an API key is shell access to your account**: give keys only to
devices and people you trust as you trust yourself. On this machine only your own account goes
keyless: Tokenia looks up which account each local connection comes from, and other accounts
need a key like any device (`keyless_other_users = true` turns that off). Give a device or account
a key with `tokenia keys add <name>` (run from your own account; it prints the key), and take it
back by deleting its line in `keys.toml`; restart after either. So anything that
forwards connections to Tokenia while running as you (an SSH or Cloudflare tunnel, a reverse proxy
started from your account) makes every caller look like you: put such a forwarder in front with
its own authentication, or don't use one. Web pages in a browser are refused, so a site you visit can't call Tokenia.

**Data:** `~/.local/share/tokenia/` (or `[storage] root`, a folder of Tokenia's own): the
database (sessions and response records), logs, temporary files and OpenCode's per-session
data (its conversations). Background results are erased after 24 h and response records after
30 days. Prompts and answers are never written to the logs. Claude Code, Codex and Cursor keep
their conversations in their own folders, as they do when you use them yourself.

## Development

```sh
pip install -e '.[test]'
pytest                             # fake CLIs and providers: no tokens spent
```

Code: `tokenia/` — `agents/` has one adapter per CLI (features that read a CLI's private files
are isolated in `agents/<cli>_files.py`, each behind a switch), `services.py` the provider
pass-through, `tools/` the MCP tool groups, `manual.py` the `/help` text.

## License

Apache-2.0, see [LICENSE](LICENSE).
