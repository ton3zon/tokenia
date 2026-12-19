"""The /help manual: Markdown built from the live configuration, also as HTML."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import html
import re

import markdown
from markdown.extensions.toc import slugify

from .config import CONFIG_DIR

VENDOR_ACCESS = """\
| `extra_access` | the agent can | Claude | Codex | Cursor | OpenCode |
|---|---|---|---|---|---|
| `none` (default) | work in the workspace and scope | accepts file edits; other tools that need approval are refused | sandbox: writes only in the workspace and scope; reads anywhere | sandbox: writes only in the workspace and scope; reads anywhere | bwrap: writes only in the workspace and scope; reads anywhere; web fetch, and web search when `mcp.toml` attaches the `search` group (see Tools) |
| `ro` | also read files anywhere and search/fetch the web | adds Read, Grep, Glob, WebSearch, WebFetch | adds live web search | same as `none` | same as `none` |
| `yolo` | anything, without approvals | `--dangerously-skip-permissions` | `--dangerously-bypass-approvals-and-sandbox` | `--yolo`, no sandbox | no sandbox |
"""


def render(state: Any, base_url: str, local_help: dict[str, str | None] | None = None) -> str:
    """The manual, with a contents line linking every section. `local_help` is each local model
    server's own manual (its /help.md, by its URL; None when it is down), shown here as its models' sections."""

    text = body(state, base_url, local_help)
    sections = re.findall(r"^## (.+)$", text, flags=re.MULTILINE)
    links = " · ".join(f"[{title.replace('`', '')}](#{slugify(title.replace('`', ''), '-')})" for title in sections)
    return text.replace("\n## ", f"\n**Contents:** {links}\n\n## ", 1)


def body(state: Any, base_url: str, local_help: dict[str, str | None] | None = None) -> str:
    config, registry = state.config, state.registry
    cfg = tilde(CONFIG_DIR)
    published = getattr(state, "published", False)  # the reference online: no machine of its own
    who = ", ".join(f"`{net}`" for net in config.allowed_clients)
    opencode = [m for m in config.models.values() if m.vendor == "opencode"]
    oc_names = ", ".join(f"`{m.id}`" for m in opencode) or ("agents on your chat models" if published else "none configured")
    oc_table = "\n".join(["| agent | chat model | |", "|---|---|---|"] + [
        f"| `{m.id}` | `{m.model}` | {m.description} |" for m in opencode]) if opencode else \
        "None is configured: add `[models.<id>]` tables to `opencode.toml` (its comments show how)."
    rows = []
    for model in config.models.values():
        inside = registry.resolved.get(model.id) or f"unavailable: {registry.problems.get(model.id, 'resolving')}"
        effort = model.effort or "–"
        rows.append(f"| `{model.id}` | agent | {model.vendor} CLI | `{inside}` | {effort} | {model.description} |")
    for svc in config.services.values():
        rows.append(f"| `{svc.id}` | {svc.type} | {svc.provider} | `{svc.model}` | – | {svc.description} |")
    models_table = "\n".join(rows)
    kinds = {svc.type for svc in config.services.values()}
    missing = [k for k in ("chat", "image", "video", "audio") if k not in kinds]
    missing_note = (f"\nNo provider has a model for {', '.join(missing)} right now (providers are files in "
                    f"`{cfg}/providers/`).\n") if missing else ""
    image_local = local_sections(config, base_url, local_help or {})
    media = {kind: [svc for svc in config.services.values() if svc.type == kind] for kind in ("chat", "image", "audio", "video")}
    listed = {kind: ", ".join(f"`{svc.id}` ({svc.who}{', on this machine: its own section follows' if svc.local else ''})"
                              for svc in found) or f"none configured (a provider file's `type = \"{kind}\"` model)"
              for kind, found in media.items()}
    example = {kind: next((svc.id for svc in sorted(found, key=lambda svc: svc.local)), f"<{kind} model>")
               for kind, found in media.items()}  # a remote one: a local server's own section has its examples
    tools = state.runs.hub.tools if getattr(state.runs, "hub", None) else config.tools
    tool_rows = "\n".join(["| group | address | runs that get it |", "|---|---|---|"] + [
        f"| `{name}` | `{base_url}/mcp/{name}` | "
        f"{', '.join(f'`{k}`' for k, names in tools.attach.items() if name in names) or 'none (attach it in mcp.toml)'} |"
        for name in config.tools.builtin]) if config.tools.builtin else "No group is on right now (`mcp.toml`)."
    sessions = len(state.store.list_sessions())
    running = sum(1 for run in state.runs.runs.values() if not run.finished)
    v1 = f"{base_url}/v1"
    status_line = ("A default install's agent models (the CLI's model name or version pattern inside); a running "
                   "Tokenia lists yours, with your providers' models, and their status." if published else
                   f"Live list (also `GET /v1/models`). Right now: {sessions} sessions, {running} responses running.")
    note = ("\n> The reference for a default install of [Tokenia](https://github.com/ton3zon/tokenia). A running "
            "Tokenia serves this manual at `/help`, for your own models, providers and settings.\n"
            if published else "")
    oc_windows = ", ".join(f"`{m.id}` {m.context_tokens // 1024}k" for m in config.models.values()
                           if m.vendor == "opencode" and m.context_tokens) or "none configured"

    return f"""# Tokenia API manual
{note}
One endpoint for the coding agents on this machine (Claude Code, Codex, Cursor, and OpenCode on
Tokenia's own chat models, as headless calls or persistent sessions), plus the chat, image, video and audio
models of the providers it is set up with (see Models).

- **Base URL:** `{base_url}/` (OpenAI-style paths under `/v1`)
- **Who can call:** {who}; everyone else gets `403`.
- **API key:** needed from every caller except Tokenia's own account on this machine (other
  accounts here need one too, unless `server.keyless_other_users`). Send
  `Authorization: Bearer <key>` (what the OpenAI SDKs do with `api_key=`) or `X-Api-Key: <key>`.
  Keys are in `{cfg}/keys.toml` on this machine: `tokenia keys add <name>` makes one (and
  prints it), deleting its line takes it back; restart after either. `/help`, `/help.md`
  and `/health` need no key. The examples below leave the key out of curl: add
  `-H "Authorization: Bearer $TOKENIA_KEY"` when calling from another device or account.
- **Format:** JSON in, JSON out (with or without a `Content-Type` header, so plain `curl -d` works); streams are server-sent events.
- **OpenAI compatible:** the official SDKs work
  (`OpenAI(base_url="{v1}", api_key="<your key>")`; from your own account on this machine any value will do). Tokenia's
  own fields go in `extra_body`.
- **Errors:** OpenAI style, `{{"error": {{"message", "type", "param", "code"}}}}`.
  `400` bad request (the message names the field), `401` missing or wrong API key,
  `402` the provider's balance is used up, `403` client address not allowed,
  `404` no such session, response or video, `409` session busy, name taken or video not ready,
  `429` the provider's rate limit, `502` the agent or provider failed, `503` model unavailable
  (for a local model, also: its server is not running, or not enough free memory to load it),
  `504` timed out.
- **Cancellation:** if the client disconnects, its agent run or provider call is stopped, except
  `background` responses and videos (those are jobs: cancel them explicitly).
- **Privacy:** prompts and responses are never logged. Background agent results are kept for
  {config.result_ttl_seconds // 3600} h so they can be fetched, then erased; a response's record (ids, status,
  token counts) is deleted after {config.record_ttl_seconds // 86400} days. Data lives in `{tilde(config.root)}`.
  Headless agent calls leave no transcript in the CLIs' own folders (`~/.claude`, `~/.codex`,
  `~/.cursor`); sessions keep theirs, which the CLI resumes from.
  Requests to a provider's models go to that provider; Tokenia keeps none of them. A provider file's
  `body` is added to each request (e.g. a provider's flag for routes that keep no prompt or answer).

## Endpoints

| method | path | purpose |
|---|---|---|
| GET | `/help` | this manual (a page in a browser, Markdown otherwise) |
| GET | `/help.md` | this manual as Markdown |
| GET | `/health` | service health and model status (for a local model: what its server says, e.g. loaded or not) |
| GET | `/v1/models` | models with type, the model inside, effort and status |
| POST | `/v1/models/load` | load a local model ahead of use (if its server offers it) |
| POST | `/v1/models/unload` | free a local model's memory; with no model, free everything (if its server offers it) |
| GET | `/v1/loras` | LoRAs a local image server offers, and whether each can be used |
| GET | `/v1/tools` | MCP tool servers: Tokenia's own groups, yours from `mcp.toml`, and which runs get them |
| POST | `/mcp/<group>` | a built-in tool group, as an MCP server (streamable HTTP) |
| POST | `/v1/chat/completions` | chat with a provider's chat model, or a headless agent call (OpenAI Chat Completions) |
| POST | `/v1/sessions` | create a session: one vendor, a workspace, a scope, instructions (inline or files), MCP servers |
| GET | `/v1/sessions` | list sessions |
| GET, PATCH, DELETE | `/v1/sessions/{{id}}` | read, change or delete a session (id or name); deleting erases its conversation |
| POST, DELETE | `/v1/sessions/{{id}}/hold` | `tokenia open` marks a session in use in a terminal, and frees it |
| GET | `/v1/sessions/events` | server-sent events: a session opened in a terminal or released; a turn on a session started or ended |
| GET | `/v1/sessions/{{id}}/history` | its last exchanges (`?limit=`, default 1): what was typed, the final reply |
| POST | `/v1/sessions/{{id}}/compact` | compact its conversation now, as the CLI's `/compact` does (Claude, Codex, OpenCode) |
| POST | `/v1/responses` | a turn in a session (`conversation`), or a headless call (OpenAI Responses) |
| GET | `/v1/responses/{{id}}` | a response; `?stream=true&starting_after=N` resumes its stream |
| POST | `/v1/responses/{{id}}/input` | a message into a running turn: the agent takes it at its next step (Claude, Codex, OpenCode) |
| POST | `/v1/responses/{{id}}/cancel` | stop a running response |
| DELETE | `/v1/responses/{{id}}` | stop it if running, and erase its record |
| GET | `/v1/quota`, `/v1/quota/{{vendor}}` | how much of the Claude and Codex plans' usage windows is left |
| POST | `/v1/images/generations` | text to image (OpenAI) |
| POST | `/v1/images/edits` | edit or combine images, masked edits (OpenAI) |
| POST | `/v1/audio/speech` | speech, voiceovers, sound effects (OpenAI) |
| POST | `/v1/videos` | start a video job (OpenAI) |
| GET | `/v1/videos/{{id}}` | a video job's status |
| GET | `/v1/videos/{{id}}/content` | download the finished video |
| DELETE | `/v1/videos/{{id}}` | cancel a queued job, or delete a finished one |

## Models

{status_line}

| id | type | runs on | model inside | effort | notes |
|---|---|---|---|---|---|
{models_table}
{missing_note}
The "runs on" column says where each runs. Agent patterns such as `gpt-*-sol` resolve to the newest model the CLI offers,
checked at start and every {config.model_refresh_seconds / 3600:g} hours; Claude Code and Codex come in three tiers: `-max` the strongest, the plain name the everyday one, `-flash` the fast, cheap one; Cursor has a `-flash` too.

## Agent options

Every agent call accepts these fields (in `extra_body` with the SDK):

| field | default | |
|---|---|---|
| `workspace` | a throwaway folder | the folder the agent starts in (headless calls only; sessions have their own) |
| `scope` | `[]` | more folders the agent may work in (passed as `--add-dir`) |
| `instructions` | none | extra instructions, like an AGENTS.md (Responses also has this field natively) |
| `extra_access` | `none` | `none`, `ro` or `yolo`: see below |
| `timeout_seconds` | {config.agent_timeout_seconds:g} | stop the agent after this long (also the maximum) |
| `priority` | `normal` | `high`, `normal` or `low`: which waiting run gets the next free run slot |
| `chat_template_kwargs` | none | OpenCode models only: passed to the chat model for this turn, e.g. `{{"enable_thinking": false}}` |
| `mcp_servers` | none | headless calls only: MCP servers for this run (see "MCP servers"); sessions keep their own |
| `tools` | `[attach]` | headless calls only: which of `mcp.toml`'s tool servers this run gets, by name (`[]`: none); see "Tools" |
| `instruction_files` | none | headless calls only: files added after `instructions`; sessions keep their own |

{VENDOR_ACCESS}
With `yolo`, Tokenia enforces nothing: the agent may change anything your account can.
**Later work is the caller's:** the CLI ends with each turn, so whatever it would keep running
for later ends too. Claude's tools for that are off in Tokenia's turns (`CronCreate`,
`CronDelete`, `CronList`, `ScheduleWakeup`, `Monitor`), as are the two that act outside the
caller (`RemoteTrigger`: cloud agents on your account; `PushNotification`: your phone). A caller
schedules later turns itself. `tokenia open` keeps them all, as in your own CLI.
Codex has no such tools.
`system` and `developer` messages are added to the instructions.

## Headless: `POST /v1/chat/completions`

Stateless, like any OpenAI endpoint: each call is a new agent run that remembers nothing of
earlier calls, in a throwaway folder unless `workspace` is given. Earlier messages in the request
are written into the prompt as a transcript. For an agent that remembers, use a
[session](#sessions-post-v1sessions). Text only (no images yet). `stream` is supported.

An agent model is always an agent, with its tools, files and MCP servers: an OpenCode model works on
the workspace through OpenCode. For the plain model without an agent, call its chat model
(see [Chat](#chat-post-v1chatcompletions)).

```python
from openai import OpenAI
client = OpenAI(base_url="{v1}", api_key="<your key>")
r = client.chat.completions.create(model="claude-flash",
        messages=[{{"role": "user", "content": "What does src/main.py do?"}}],
        extra_body={{"workspace": "~/projects/myapp", "extra_access": "ro"}})
print(r.choices[0].message.content)
```

The answer is all text the agent wrote during the run, including its notes between tool uses.

## Sessions: `POST /v1/sessions`

A session keeps the agent's own conversation (the CLI resumes it), its workspace, scope and
instructions. It is tied to one vendor; each turn may use any of that vendor's models (for
OpenCode, e.g. a fast model for a quick turn, then a stronger one).

**Its id is the CLI's own conversation id**, after the CLI's name: `claude:1389…`, `codex:01a2…`,
`cursor:61867b2b…`, `opencode:ses_…`. Claude, Cursor and OpenCode name the conversation when the
session is made; Codex can't before a turn, so making a Codex session runs a short one first
(a few seconds, and the conversation starts with it).

```sh
curl {base_url}/v1/sessions -d '{{"vendor": "claude", "name": "myapp",
  "workspace": "~/projects/myapp", "scope": ["~/projects/shared-lib"],
  "instructions": "Run the tests before you say you are done."}}'
```

| field | default | |
|---|---|---|
| `vendor` | required | `claude`, `codex`, `cursor` or `opencode` |
| `id` | none | take over a conversation you had in the CLI: see below |
| `name` | none | a unique name; usable in place of the id |
| `workspace` | required | an existing folder (with `id`: where the conversation ran) |
| `scope` | `[]` | more folders |
| `instructions` | none | applied on every turn, like an AGENTS.md for this session |
| `instruction_files` | `[]` | files read again at the start of every turn and added after `instructions` |
| `mcp_servers` | none | MCP servers the agent can use on every turn: see "MCP servers" |
| `tools` | `null` | which of `mcp.toml`'s tool servers its turns get, by name (`[]`: none; `null`: what `[attach]` gives its model); `PATCH` replaces the list: see "Tools" |
| `permission_tool` | none | Claude only: `{{"server", "tool"}}`, one of its MCP servers' tools, asked what a person would be: see "MCP servers" |

`PATCH /v1/sessions/{{id}}` changes any of these from the next turn; `null` clears instructions,
and `instruction_files` and `mcp_servers` replace the whole list or set (`null` removes them).

Instruction files must exist when given (absolute paths, or from `~`), and each may hold up to
{config.max_instructions:,} characters. They are read when a turn starts, so editing one changes every session that
uses it from its next turn, with no `PATCH`. If one can't be read then, the turn fails with an
error naming it, without starting the agent.
One turn runs at a time: a second one gets `409` with code `session_busy`.

**Deleting a session deletes its context:** `DELETE /v1/sessions/{{id}}` erases the conversation
Tokenia started for it, wherever the CLI keeps it: Claude's transcript and its files in
`~/.claude`, Codex's thread (through `codex delete`, which also clears it from Codex's own
databases), Cursor's chat in both of its folders, OpenCode's session folder. If the CLI can't
delete it, the answer is `502` and the session stays, so you can try again. A deleted session
never comes back: a turn naming an id Tokenia doesn't know gets `404`.
A **shared** session (`"shared": true`: one taken over from the CLI, below) is different: the
conversation is yours and the CLI's, so deleting the session only drops Tokenia's record and
leaves the conversation where it is (for OpenCode, Tokenia's copy goes; your original stays).

### Sharing sessions with the CLIs

Claude, Codex and Cursor keep a session's conversation in their usual folders (`~/.claude`,
`~/.codex`, `~/.cursor`), so it is the same conversation you'd see in the CLI.

- **Continue a session in the CLI:** `tokenia open <session>` (on this machine) starts the CLI in
  the session's workspace, with its scope, instructions and MCP servers; extra arguments go to
  the CLI (`tokenia open myapp -- --model opus`). Until you quit, turns from the API get `409`
  `session_busy`, so the two never write to the conversation at once. Codex and Cursor get the
  session's instructions with Tokenia's turns only, and Cursor takes no MCP servers here. Plain
  `claude --resume <id>`, `codex resume <id>` and `agent --resume <id>` (or their pickers) work
  too, without the setup.
- **Open in a terminal, however it was opened:** Tokenia sees a session open in a CLI window,
  `tokenia open` or not: Claude's record of its running CLIs, and the locks Codex and Cursor keep
  on an open conversation. Meanwhile a session shows `"open_in_terminal": true` and
  `"terminal": {{"cli": …, "pid": …}}` (for Codex, the pid of its background service), and turns
  get `409` `session_busy`. It is free again when the window is closed: at once for Claude and
  Cursor, about a minute later for Codex (its background service keeps the conversation that
  long). An open window holds its own copy of the conversation, so even an idle one holds turns.
- **Be told at once:** `GET /v1/sessions/events` (server-sent events) sends `session.opened`
  (`{{"type", "session", "terminal"}}`) and `session.released` (`{{"type", "session"}}`) within about
  a second; on connecting, a `session.opened` for each session open now. A `session.opened` can
  come again for a session already open when where it is open changes (after `tokenia open` on
  Codex: `tokenia open`, then `codex` until its service lets go). A comment line every 15 s keeps
  the connection alive. A session open in a terminal can't be deleted (`409`), and `tokenia open`
  refuses a session already open in another window.
  Every turn on a session is announced too, whoever started it: `session.turn.started`
  (`{{"type", "session", "response", "origin"}}`) and `session.turn.ended` (the same plus
  `status`); on connecting, a `session.turn.started` for each turn running now. `origin` is the
  label the turn was started with, or `null`: so a caller can tell its own turns from others'
  (another app's, a person's at the API) and show them or wait for them. No message text is sent:
  read the turn with `GET /v1/responses/{{id}}`.
- **Make a session of a CLI conversation:** `POST /v1/sessions {{"id": "claude:<its id>", "name": "…"}}`
  (or `tokenia import claude:<id>`): a shared session. Tokenia finds it, and its folder becomes the workspace unless
  you give one. While its CLI window is still open, the session's turns get `409` until it is closed.
  The answer has `last_exchange`, where the conversation left off (`null` if it has none).
- **See what was said:** `GET /v1/sessions/{{id}}/history?limit=N` gives a session's last N
  exchanges (1 to 100, default 1), oldest first: `{{"user", "assistant", "at"}}`. That's what was
  typed and the agent's final reply, as text: no tool calls, their output or thinking, and
  `assistant` is `null` for a turn cut off before replying. It reads the CLI's own files when
  asked (Tokenia keeps no copy), so turns had in a terminal are there too: after
  `session.released`, this shows what was done there. Cursor records times to the minute.
- **How full its context is:** each turn's `usage` has `context_tokens` (what the conversation
  holds after the turn's last model call, the main agent's only) and `context_window` (that
  model's window). `GET` on a session gives the latest as `"context": {{"used_tokens", "window",
  "model", "at"}}`; it's left out until a turn has told (or once that turn's record expired).
  After a Codex compaction it comes from Codex's own files. `context_tokens` is `null` just after a
  compaction whose new size the CLI didn't give (OpenCode); the next turn tells it.
- **Compact now:** `POST /v1/sessions/{{id}}/compact {{"instructions"?, "model"?, "background"?,
  "timeout_seconds"?, "priority"?, "origin"?}}` summarizes the conversation to free its context, as `/compact`
  does in the CLI. It runs like a turn: `409` while the session is busy or open in a terminal, a run
  slot, and a response object as the answer (`status`, `usage` with the new context size, Codex
  and Claude). `model` (by default the session's last one) writes the summary. `instructions`
  (what to keep) only work with Claude. Cursor can't compact on request (`501`,
  `compact_unsupported`); it compacts on its own. `GET /v1/models` shows which can
  (`"compact": true`). Instructions sent in Codex's messages are sent again on the next turn, as the
  summary may have dropped them. Every CLI also compacts on its own when its context runs full.
- **OpenCode** keeps each session in its own folder (`{tilde(config.root)}/agents/`), apart from your
  own OpenCode: `tokenia open` uses that folder (OpenCode asks before acting, as there is no
  sandbox), and taking over one of your OpenCode conversations copies it in, so the two go their
  own ways. Give `workspace` with it: OpenCode doesn't record the folder.
- **When a CLI changes its files:** history, terminal detection, deleting a conversation,
  importing one, and Codex's context read Claude's, Codex's and Cursor's private files, which they
  don't document. If a new version breaks one, it can be switched off in that CLI's file
  (`claude.toml`, `codex.toml`, `cursor.toml`: `[internals]`, e.g. `history = false`) until a fix
  comes. Off: `history` answers `501` `history_unavailable` (and an import's `last_exchange` is
  `null`); `terminal` never notices a CLI window; `erase` keeps the conversation when a session is
  deleted, as for a shared one, and headless calls may leave theirs behind; `import` answers `501`
  `import_unavailable`; Codex's `context` stays unknown when its output doesn't say. OpenCode
  works through its own API and has no such switches.
- **After a CLI upgrades:** `tokenia selftest [claude codex cursor opencode]` (on this machine)
  checks each through the API, on a throwaway session with one of its models: a turn, its
  activity and context, a message mid-turn, history, compacting, noticing the CLI open in a
  terminal (started in a pseudo-terminal), and deleting. Each check says `ok`, `FAIL`, `n/a` (the
  CLI can't) or `off` (switched off); a broken one is what to switch off until a fix comes.

## Turns: `POST /v1/responses`

OpenAI Responses. With `conversation` set to a session id or name, only the new message is
sent; without it, it is a headless call like chat completions.

```python
r = client.responses.create(model="claude", conversation="myapp",
        input="Add a test for the login form.", extra_body={{"extra_access": "none"}})
print(r.output_text)
```

| field | default | |
|---|---|---|
| `model` | required | a model of the session's vendor |
| `input` | required | a string, or message items (text only) |
| `conversation` | none | session id or name |
| `background` | false | return at once; the run continues even if the client leaves |
| `stream` | false | Responses events; each has a `sequence_number` |
| `origin` | none | who started the turn, a short label of yours (e.g. `telegram:alice`, up to 128 characters): shown on the response and in the session events |

**Long tasks:** send `background: true`, then poll `GET /v1/responses/{{id}}` until `status` is
`completed`, `failed` or `cancelled`, or stream it with `GET /v1/responses/{{id}}?stream=true`
(add `&starting_after=N` to resume after event N). `POST /v1/responses/{{id}}/cancel` stops it.

Statuses: `queued` (waiting for one of {config.max_concurrent_runs} run slots), `in_progress`, `completed`,
`failed` (`error.message` says why), `cancelled`.

A failed turn's `error.code` tells what to do next:
- `usage_limited`: the plan's usage limit stopped it, perhaps before any work. Details:
  - `vendor`.
  - `window`: `"5h"` or `"weekly"`.
  - `resets_at`: seconds since 1970.

  The CLI reports these, or Tokenia takes them from the CLI's quota. One is left out when neither
  says. Send the turn again after `resets_at`. Without `background` or `stream`, Chat Completions
  answers `429` with the same fields.
- `interrupted`: Tokenia stopped (restart, crash) while it ran. The conversation keeps all
  that was done until then, so a turn saying to check the current state and go on picks it up.
- `agent_error`: anything else; `message` says what.

**Talking to a running turn (Claude, Codex, OpenCode):** `POST /v1/responses/{{id}}/input {{"input": "…"}}`
sends a message into a turn while it runs, as typing in the CLI does. The agent takes it before
its next model call and goes on: its work isn't stopped, and its sub-agents and background jobs
keep running. A step already started (a long command) finishes first, so the message waits for it.
- The answer is `{{"object": "response.input", "response", "status"}}`. Sent while the turn is
  queued or its CLI is starting, it waits and goes in as soon as the CLI is up.
- `409` (`turn_ended`): the turn has ended, or is ending. Send the message as a new turn.
- `502` (`input_failed`): the CLI didn't take it. Send it again, or as a new turn.
- `501` (`input_unsupported`): Cursor, whose headless mode can't. Cancel and send a new turn instead.
- A message taken that never reached the agent shows on the response as `undelivered_input`
  (how many, the last ones sent), e.g. when the turn failed before its CLI was up, or Codex had
  just ended the turn. Send those again as a new turn.
- How: Claude reads messages on its input, Codex's turns run on its app server (`turn/steer`),
  and OpenCode's on a private server in the sandbox (a "steer").
- A Claude turn stays open while its background work runs, and answers a message at once, even
  while it waits. Its reply to the message is part of the turn's output (a new item in `output`
  when it replies separately).

When all run slots are busy, a freed slot goes to the waiting run with the highest `priority`,
and among equals to the one that came first. A running turn is never stopped for another.

**What the agent is doing:** while a turn runs, its stream carries a
`response.output_item.added` / `.done` pair for each step, besides the reply. Each item takes
the next `output_index` as it starts: the reply is item 0, and a later reply (after background
work) is a new message item after the steps before it. The stream's `response.completed` lists
every streamed item at its index:

```
{{"type": "response.output_item.added", "output_index": 3,
 "item": {{"type": "agent_activity", "id": "act_…", "kind": "command", "summary": "pytest -q",
          "status": "in_progress", "parent": null}}}}
```

- `kind`: `command`, `edit` (the files), `read` (reads and searches), `web`, `mcp`
  (`server.tool`), `subagent` (its description), `plan`, `other`.
- `status`: `in_progress`, then `completed` or `failed` in the `.done` event. OpenCode tells of a
  step only once it has ended: its `added` and `done` come together.
- `parent`: the `subagent` item a sub-agent's step belongs to, or `null`.
- `plan`: the agent's to-do list, with `steps: [{{"text", "status"}}]` and a summary like
  "3 of 7 done; now: …". Each change is a new item, sent as `added` and `done` at once.
- A summary is one line of at most 200 characters, and never a tool's output or a file's
  contents. These items are live only: never stored, and not in `GET` (its `output` has the
  replies alone).
  A background job or sub-agent ends when it is done, not when the agent hears it started.
  A step still running when a turn is cancelled or times out gets no `.done`: it stopped with it.

**When the turn ends:**
- `still_running` lists the background work the CLI started and hadn't seen end, as
  `[{{"kind", "summary"}}]`. It's usually empty: Claude waits for its own background work. A job
  detached with `setsid` is no longer the CLI's, so it isn't listed.
- When the agent replied, did background work and replied again (Claude), `output` has a message
  item per reply, in order. The last one is its final reply. `output_text` and the text stream
  still have all of it.
- Both are there while the response is in memory, like the live object, and not after a
  restart.

## MCP servers

A session (or a headless call) can bring its own MCP servers, streamable HTTP only, each with
its own headers:

```json
"mcp_servers": {{"chat": {{"url": "http://127.0.0.1:8765/mcp",
                           "headers": {{"Authorization": "Bearer …"}}}}}}
```

- Names: letters, digits, `_` and `-`, up to 64 characters.
- The agent may call their tools without asking, at every `extra_access` level.
- Headers are secrets: `GET` shows them as `"…"`, they are never logged, and they reach the CLI
  through a file or environment only your account can read, never on its command line. A
  session's are stored with it and erased when it is deleted.
- **Claude Code:** only these servers load (`--strict-mcp-config`), not your own MCP setup.
  **Codex:** added to your own `~/.codex` servers. **OpenCode:** added to its session config.
  **Cursor:** its CLI has no way to take them per run, so a Cursor session or call with
  `mcp_servers` gets `400`.
- **`timeout`** (seconds, optional): how long one of its tool calls may take, for tools that
  wait for a person. Codex gets it per server (`tool_timeout_sec`). Claude has one setting for
  all servers (`MCP_TOOL_TIMEOUT`), so the longest `timeout` among a turn's servers applies. OpenCode doesn't
  use it.

**Approvals and questions (Claude sessions):** set `"permission_tool": {{"server": "chat",
"tool": "approve"}}` on a session (create or `PATCH`; `null` removes it). The server must be one
of the session's. Claude then calls that tool where a person would have been asked:
- **approvals,** outside `yolo`: commands beyond file edits in the workspace (edits are allowed
  without asking);
- **its `AskUserQuestion` questions,** in every mode. Without a permission tool, Claude doesn't
  offer that tool in Tokenia's turns at all.

The tool gets `{{"tool_name", "input", "tool_use_id"}}` and answers, as JSON text, either
`{{"behavior": "allow", "updatedInput": {{…the input…}}}}` or `{{"behavior": "deny", "message": "…"}}`.
For `AskUserQuestion`, the input is `{{"questions": [{{"question", "header", "options": [{{"label",
"description"}}], "multiSelect"}}]}}`; answer with the input plus `"answers": {{"<question>": "<label>"}}`.
Return the JSON as the tool's text only, with no `structuredContent`. Claude reads a structured copy
instead of the text, finds no `behavior` and fails ("returned an invalid result"). The Python MCP
SDK adds one to a tool returning `str`: turn it off with `structured_output=False`.
The turn waits meanwhile, holding its run slot, up to its own time limit. Other vendors get `400`:
Codex runs with approvals off (Tokenia's turns answer none of its questions), Cursor's headless mode can't ask, and OpenCode's sandbox decides
instead. `tokenia open` doesn't use it: you're there to answer.

## Tools: `/mcp/<group>`

Tokenia serves tool groups of its own as MCP servers (streamable HTTP), for its agents and any
other MCP client: from this machine with no key, from other allowed devices with an API key.

{tool_rows}

`{cfg}/mcp.toml` turns groups on (`[builtin.<group>]`), names your own servers
(`[servers.<name>]`: `url`, secret `headers`, `timeout`) and says which runs get which
(`[attach]`: an agent model's list, else its platform's, else `default`). Attached servers are
added to every turn of those runs like a session's `mcp_servers` (the same rules per CLI, above);
a session's or call's own server of the same name replaces one. When `search` is attached to
OpenCode, its own `websearch` (which needs an Exa account) is turned off. Your servers and `[attach]` are read again within a few
seconds of an edit (for runs that start after it); turning a built-in group on or off, or changing
its settings, takes `tokenia restart`.

- **Per session or call:** `"tools": ["search", "kb"]` gives exactly those (built-in groups or
  your servers, by name), in place of `[attach]`; `[]` gives none; left out or `null`, `[attach]`
  decides. A session keeps its list (`PATCH` replaces it); a name later removed from `mcp.toml`
  is skipped. This is how a server that is attached to nothing (say, a server meant for one session only)
  reaches just that session, with its URL and secret headers kept in `mcp.toml`.
- **Exclusive servers:** `exclusive = true` on a server marks it as one identity (a Telegram
  account, a mailbox): meant for one session at a time. Tokenia reports it in `GET /v1/tools`
  and keeps it out of `[attach]` (which gives a server to many runs); which session gets it is
  the caller's choice, by naming it in that session's `tools`.
- **The list:** `GET /v1/tools` → `{{"data": [{{"name", "builtin", "url", "description", "tools":
  [{{"name", "description"}}]}}], "attach", "defaults": {{"<agent model>": [...]}}}}` (built-in groups
  list their tools; your servers show name, URL and `exclusive`). `GET /v1/models` shows each agent
  model's defaults as `tools`.

- **`web_search`** (group `search`): `query`, and optional `count`, `page`, `time_range` (`day`,
  `week`, `month`, `year`), `category` (`general`, `news`, `it`, `science`), `language`,
  `safesearch` (0–2). Returns numbered results as text: title, URL, snippet, date, engines.
  Reading a page is left to the agent's own fetch tool. Queries are not logged.
- **`generate_image`**, **`edit_image`**, **`list_loras`** (group `image`): on the image models
  `[builtin.image]` lists (`model`; the first is the default), through this API, so each works as
  it does here: `prompt`, `size`, `n`, `seed`, `background` and, in edits, `mask` (if the model
  takes them); for a local model also `loras`, `steps`, `guidance`, `negative_prompt`,
  `prompt_expand`. Edits take `images`
  (paths). An agent run's files are saved in its workspace, in `folder` (default `media`;
  any folder inside its workspace or scope) as `name` (default: from the prompt), never over an
  existing file; the tool answers with the paths. Inputs too must be inside the workspace or
  scope. Another MCP client gets the images inline (and gives inputs as `data:` URLs).
- **`start_video`**, **`video_status`**, **`cancel_video`** (group `video`): a video is a job of a
  few minutes. `start_video` takes `prompt`, and optional `first_frame`, `last_frame`, `references`
  (up to 9 images; paths or http(s) URLs), `seconds`, `ratio`, `resolution`, `audio`, `seed`,
  `model`, `folder`, `name`, and answers with the job id at once. `video_status` (`id`, `wait` up
  to 300 s to block until it is done) saves the finished video and its last frame like the image
  tools, once, and answers with the paths (other clients get the download address). Built-in
  groups get a 600 s tool timeout in the CLIs that take one.
- **`speak`** (group `audio`): `text`, and optional `instructions` (tone, accent, or a sound
  effect), `voice`, `speed`, `volume`, `pitch`, `format`, `model`, `folder`, `name`. Saves the audio
  like the image tools (inline for other clients) and answers with the path and length.
- **`describe_image`** (group `vision`): `images` (paths, or http(s) or `data:` URLs) and a
  `question`; a chat model that sees (`[builtin.vision]` `models`) answers as text. For agents
  whose own model can't see images.

```sh
claude mcp add --transport http search {base_url}/mcp/search    # e.g. for your own Claude Code
```

## Quota: `GET /v1/quota`

How much of each plan usage window is left for Claude Code and Codex, asked from the CLIs
themselves (Claude's `/usage`, Codex's app-server; no model call, about a second). Answers are
reused for {config.quota_cache_seconds:g} s. Cursor's CLI doesn't report usage.

```json
{{"object": "quota", "vendor": "codex", "plan": "plus", "checked_at": 1796614500, "error": null,
 "windows": [{{"name": "5h", "budget_left_pct": 65, "time_left_pct": 26, "used_pct": 35,
              "resets_at": 1796619190, "window_seconds": 18000}},
             {{"name": "week", "budget_left_pct": 88, "time_left_pct": 44, ...}}]}}
```

- Windows: `5h`, `week`, and for Claude also per-model weeks such as `week_fable`.
- `budget_left_pct` above `time_left_pct` means there is room to spare; below, the window will
  run out before it resets at this pace.
- A window whose reset time has passed shows 100% budget and no `resets_at`: it has started over.
- Claude shows reset times rounded (e.g. "2pm"), so its `time_left_pct` is approximate.
- If a CLI can't be asked, its entry has `error` and no windows.

## OpenCode: {oc_names}

OpenCode runs as an agent on Tokenia's own chat models (each set in `opencode.toml`):

{oc_table}

All work in a session, switchable from turn to turn. OpenCode is told a smaller window than each
model takes ({oc_windows}) and compacts the conversation below it, which keeps the models focused.

- **Switching to a smaller window:** if the conversation is too big for the new model's window
  (over 80% of it, or the window less the model's reply limit, whichever is lower), the model
  of the session's last turn summarizes it first. That model saw the whole history, so it keeps
  what matters better than the smaller one could. The summary replaces the history for good:
  switching back doesn't bring the details back. The turn takes a few seconds more, and its
  `usage` includes the summary's tokens.

- **Thinking:** each model's default is in `opencode.toml` (`options`), sent with every request.
- **Instructions:** a session's instructions are a file OpenCode reads; when they change, OpenCode
  tells the model which ones now apply.
- **Data:** each session keeps OpenCode's own config and conversation under
  `{tilde(config.root)}/agents/<session id>/`, deleted with the session; a headless call's is deleted
  when it ends.
- **Settings:** `{cfg}/opencode.toml`: text added to every run (`instructions`), OpenCode's own
  options (`[settings]`, e.g. MCP servers, or `[settings.agent.build]` `prompt` to replace its system
  prompt), and its models (`[models.opencode-*]`).

## Chat: `POST /v1/chat/completions`

The `chat` models in the table are plain chat models at their providers, not agents: the request is passed on as it is, with the provider's model name, and its answer
comes back unchanged.
- **Models:** {listed["chat"]}

Streaming, sampling fields and images in messages work as with OpenAI.

```python
r = client.chat.completions.create(model="{example["chat"]}", messages=[{{"role": "user", "content": [
        {{"type": "text", "text": "What is in this picture?"}},
        {{"type": "image_url", "image_url": {{"url": "data:image/png;base64,..."}}}}]}}])
```

Fields the provider knows beyond OpenAI's (e.g. `thinking`, `reasoning`) pass through via `extra_body`.
A prompt too long for the model gets `400` with code `context_length_exceeded`, as from OpenAI,
whatever words the provider used.

## Images: `/v1/images`

OpenAI's image endpoints. The request goes to the model's provider as it came (JSON or
multipart, every field and file), with the provider's model name; the answer comes back
unchanged, with Tokenia's model id.

- **Models:** {listed["image"]}

```python
import base64
r = client.images.generate(model="{example["image"]}", prompt="a red fox in fresh snow, golden hour", size="1536x1024")
open("fox.png", "wb").write(base64.b64decode(r.data[0].b64_json))

client.images.edit(model="{example["image"]}", image=[open("cat.png", "rb"), open("park.png", "rb")],
                   prompt="Put the cat from image 1 on the bench in image 2")
```

| field | |
|---|---|
| `prompt` | required |
| `n`, `size` | how many, and `WIDTHxHEIGHT`; what each model takes is the provider's |
| `response_format` | `b64_json` or `url` |
| `output_format` | `png`, `jpeg`, `webp` |
| `image` (edits) | multipart files `image` / `image[]` |

Any other field (a `mask`, a `seed`, more references, LoRAs, `service_tier`, ...) goes to the
provider unchanged, through `extra_body` with the SDKs; what it accepts, and its limits, are the
provider's.

{image_local}

## Audio: `POST /v1/audio/speech`

OpenAI's speech endpoint, passed on to the model's provider the same way. The answer is the
audio file as the provider sent it (and its `X-Audio-Duration` header, if any: the length in seconds).

- **Models:** {listed["audio"]}

```python
r = client.audio.speech.create(model="{example["audio"]}", voice="alloy",
        input="Welcome home.", instructions="warm and calm")
open("welcome.mp3", "wb").write(r.content)
```

| field | |
|---|---|
| `input` | required: the text |
| `voice` | a voice name or id the provider knows |
| `instructions` | how to say it: tone, pace, accent |
| `response_format` | `mp3`, `opus`, `aac`, `flac`, `wav`, `pcm` |
| `speed` | 0.25–4 in OpenAI's API |

Any other field goes to the provider unchanged (`extra_body`).

## Video: `/v1/videos`

OpenAI's video jobs: create one, poll it, then download it. Jobs live at the provider (Tokenia
stores nothing); how long a finished video stays there is the provider's. Status, download and
delete go to whichever provider has the job.

- **Models:** {listed["video"]}

```python
import time
v = client.videos.create(model="{example["video"]}", prompt="Waves at dusk, slow dolly in", seconds="4", size="1280x720")
while (v := client.videos.retrieve(v.id)).status in ("queued", "in_progress"):
    time.sleep(10)
client.videos.download_content(v.id).write_to_file("waves.mp4")
```

| request | |
|---|---|
| `POST /v1/videos` | `prompt` (required), `seconds`, `size`, `input_reference` (a first frame: multipart file) |
| `GET /v1/videos/{{id}}` | the job: `status` is `queued`, `in_progress`, `completed` or `failed` (`error` says why) |
| `GET /v1/videos/{{id}}/content` | the finished video; `?variant=...` as the provider offers (e.g. a thumbnail) |
| `DELETE /v1/videos/{{id}}` | cancel or delete the job |

Any other field (references, a last frame, sound, a seed, a resolution, ...) goes to the
provider unchanged (`extra_body`).

## Service

- `GET /health` → `{{"status": "ok", "models": {{"claude": "ready", ...}}, "local": [...], "running": 0}}` (`local`: the models of local servers)
- `GET /v1/models` → OpenAI model list plus `type`, `vendor` or `provider`, `model` (the model inside), `effort`,
  `status` (agents: `ready` or `unavailable`; a local server's model: its server's own status, else `ready` when it lists the model, `unavailable` when it is down),
  for agents what works with their CLI: `compact` (compact on request), `input` (a message mid-turn), `activity`
  (the stream shows its steps), `history` (off when switched off), and for a local server's model any of
  `loras`, `memory` and `prompt_expander` its server reports.
- `GET /v1/loras` → `{{"data": [{{"name", "model", "file", "size_mb", "usable", "problem"}}], "folder"}}`; `problem`
  says why a LoRA can't be used.
- Logs: `{tilde(config.log_dir)}` (requests and run metadata only).
- Settings, in `{cfg}/`: `config.toml` (server, storage, agents' limits and timeouts,
  providers' timeouts; an unknown setting is an error); one file per agent platform (`opencode.toml`, `claude.toml`,
  `codex.toml`, `cursor.toml`: executable, settings, models, `[internals]` switches); API keys (`keys.toml`);
  tool servers (`mcp.toml`). Commented lines show the defaults.
- Providers, one file each in `{cfg}/providers/`: any API in OpenAI's format. Requests
  go through as they are (fields Tokenia doesn't know included), with the provider's model name:

```toml
# providers/openrouter.toml
base_url = "https://openrouter.ai/api/v1"
api_key = "..."                    # sent as a Bearer token; none for a server that needs none
# name = "OpenRouter"              # in messages; default: the file's name
# local = false                    # true: a model server on this machine (see below)
# timeout_seconds = 900            # one request; default: [services]' timeout for its type
# enabled = true
[body]                             # optional: added to every request, winning over the caller's
provider = {{ data_collection = "deny" }}

[models.chat-fast]
type = "chat"                      # chat, image, audio or video
model = "deepseek/deepseek-chat"   # the provider's name for it
description = "DeepSeek chat via OpenRouter"
```

  A **local** server (`local = true`, e.g. vLLM, llama.cpp, Ollama or your own) shows its models'
  status from its `GET /models` (`ready` when listed, or the server's own `status` field). If the
  server also offers them, Tokenia passes on `POST /models/load` and `/models/unload`,
  `GET /loras`, and shows its `GET /help.md` (a Markdown manual, from its first `##`) in this manual.
- Settings are read at start: after editing, restart with `tokenia restart`. `mcp.toml`'s `[servers]`
  and `[attach]` are the exception: they are read again within seconds of an edit.
  A restart fails any running turn, so `tokenia restart` waits for none to run (or `--force`). Instruction files are
  the exception: they are read at the start of every turn.
"""


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tokenia · API manual</title>
<style>
:root {
  --bg: #fbfbfa; --panel: #ffffff; --text: #1d1d1f; --muted: #6b6b70; --line: #e4e4e7;
  --accent: #2f6fdb; --code: #f3f3f1; --ok: #1f9d55; --warn: #c98a00; --off: #a1a1aa; --bar: #e9e9ec;
}
@media (prefers-color-scheme: dark) {
  :root { --bg: #151517; --panel: #1c1c1f; --text: #ececef; --muted: #9a9aa3; --line: #2c2c31;
          --accent: #7aa7ff; --code: #232327; --ok: #3fbf7f; --warn: #e0b040; --off: #5c5c66; --bar: #2a2a2f; }
}
* { box-sizing: border-box; }
html { scroll-padding-top: 76px; }
body { margin: 0; background: var(--bg); color: var(--text);
       font: 15px/1.6 -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif; }
header { position: sticky; top: 0; z-index: 5; display: flex; gap: 18px; align-items: center; flex-wrap: wrap;
         padding: 10px 22px; background: var(--panel); border-bottom: 1px solid var(--line); }
header .brand { font-weight: 650; font-size: 16px; color: inherit; text-decoration: none; }
header .base { color: var(--muted); font: 13px ui-monospace, SFMono-Regular, Menlo, monospace; }
#models { display: flex; gap: 6px; flex-wrap: wrap; }
.chip { font-size: 12px; padding: 2px 9px; border-radius: 999px; border: 1px solid var(--line); color: var(--muted);
        display: inline-flex; align-items: center; gap: 6px; white-space: nowrap; }
.chip::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: var(--off); }
.chip.loaded, .chip.busy { color: var(--text); } .chip.loaded::before, .chip.busy::before { background: var(--ok); }
.chip.loading::before { background: var(--warn); }
.layout { display: grid; grid-template-columns: 250px minmax(0, 1fr); max-width: 1320px; margin: 0 auto; }
nav { position: sticky; top: 58px; align-self: start; height: calc(100vh - 58px); overflow-y: auto;
      padding: 18px 10px 40px 22px; border-right: 1px solid var(--line); }
nav input { width: 100%; margin-bottom: 10px; }
nav a { display: block; color: var(--muted); text-decoration: none; padding: 3px 8px; border-radius: 6px; font-size: 14px; }
nav a.l2 { color: var(--text); font-weight: 560; margin-top: 8px; }
nav a.l3 { padding-left: 20px; font-size: 13px; }
nav a:hover, nav a.active { background: var(--code); color: var(--accent); }
main { padding: 8px 40px 80px; min-width: 0; }
h1 { font-size: 28px; margin: 26px 0 8px; }
h2 { font-size: 22px; margin: 44px 0 10px; padding-top: 18px; border-top: 1px solid var(--line); }
h3 { font-size: 17px; margin: 28px 0 8px; }
h2 .anchor, h3 .anchor { color: var(--off); text-decoration: none; margin-left: -18px; padding-right: 6px;
                         visibility: hidden; font-weight: 400; }
h2:hover .anchor, h3:hover .anchor { visibility: visible; }
a { color: var(--accent); }
code { font: 13px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace; background: var(--code); padding: 1px 5px; border-radius: 5px; }
pre { position: relative; background: var(--code); border: 1px solid var(--line); border-radius: 10px;
      padding: 14px 16px; overflow-x: auto; }
pre code { padding: 0; background: none; }
pre button { position: absolute; top: 8px; right: 8px; font-size: 12px; padding: 2px 9px; border-radius: 6px;
             border: 1px solid var(--line); background: var(--panel); color: var(--muted); cursor: pointer; opacity: 0; }
pre:hover button, pre button:focus { opacity: 1; }
.table { overflow-x: auto; margin: 12px 0 18px; }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
th, td { text-align: left; vertical-align: top; padding: 7px 10px; border-bottom: 1px solid var(--line); }
th { font-weight: 600; color: var(--muted); font-size: 13px; background: var(--panel); position: sticky; top: 0; }
tr:hover td { background: color-mix(in srgb, var(--code) 60%, transparent); }
input[type=search] { font: inherit; font-size: 14px; padding: 6px 10px; border-radius: 8px;
                     border: 1px solid var(--line); background: var(--panel); color: var(--text); }
.filter { display: flex; align-items: center; gap: 10px; margin: 14px 0 -4px; color: var(--muted); font-size: 13px; }
.filter input { width: 260px; }
@media (max-width: 860px) {
  .layout { grid-template-columns: 1fr; }
  nav { position: static; height: auto; border-right: 0; border-bottom: 1px solid var(--line); padding: 12px 18px; }
  main { padding: 0 18px 60px; }
}
</style>
</head>
<body>
<header>
  <span class="brand">Tokenia</span>
  <span class="base">@@BASE@@/</span>
  <span id="models" title="Models that run on this machine"></span>
</header>
<div class="layout">
<nav>
  <input type="search" id="navfilter" placeholder="Jump to…" aria-label="Filter the menu">
@@NAV@@
</nav>
<main>
@@BODY@@
</main>
</div>
<script>
// Copy buttons on examples
document.querySelectorAll("pre").forEach(pre => {
  const b = document.createElement("button");
  b.textContent = "copy";
  b.onclick = async () => {
    await navigator.clipboard.writeText(pre.querySelector("code").innerText);
    b.textContent = "copied"; setTimeout(() => b.textContent = "copy", 1200);
  };
  pre.appendChild(b);
});
// Tables scroll sideways on narrow screens; long ones get a filter
document.querySelectorAll("main table").forEach(t => {
  const wrap = document.createElement("div"); wrap.className = "table";
  t.parentNode.insertBefore(wrap, t); wrap.appendChild(t);
  const rows = [...t.tBodies[0]?.rows || []];
  if (rows.length < 12) return;
  const bar = document.createElement("div"); bar.className = "filter";
  const input = document.createElement("input"); input.type = "search"; input.placeholder = "Filter " + rows.length + " rows…";
  const count = document.createElement("span");
  input.oninput = () => {
    const q = input.value.trim().toLowerCase(); let n = 0;
    rows.forEach(r => { const hit = !q || r.innerText.toLowerCase().includes(q); r.style.display = hit ? "" : "none"; n += hit; });
    count.textContent = q ? n + " shown" : "";
  };
  bar.append(input, count); wrap.parentNode.insertBefore(bar, wrap);
});
// Menu filter and the current section
const links = [...document.querySelectorAll("nav a")];
document.getElementById("navfilter").oninput = e => {
  const q = e.target.value.trim().toLowerCase();
  links.forEach(a => a.style.display = !q || a.textContent.toLowerCase().includes(q) ? "" : "none");
};
const byId = Object.fromEntries(links.map(a => [a.getAttribute("href").slice(1), a]));
const seen = new IntersectionObserver(entries => entries.forEach(en => {
  if (en.isIntersecting) { links.forEach(a => a.classList.remove("active")); byId[en.target.id]?.classList.add("active"); }
}), { rootMargin: "-70px 0px -75% 0px" });
document.querySelectorAll("h2[id], h3[id]").forEach(h => seen.observe(h));
// Live status from /health
async function status() {
  try {
    const h = await (await fetch("health", { cache: "no-store" })).json();
    const local = Object.entries(h.models).filter(([name]) => (h.local || []).includes(name));
    document.getElementById("models").replaceChildren(...local.map(([name, st]) => {
      const c = document.createElement("span"); c.className = "chip " + st; c.textContent = name; c.title = st; return c;
    }));
  } catch (e) { document.getElementById("models").textContent = "status unavailable"; }
}
status(); setInterval(status, 5000);
</script>
</body>
</html>
"""



def local_sections(config: Any, base_url: str, local_help: dict[str, str | None]) -> str:
    """Each local model server's manual from its first `##` on, with Tokenia's URL and model
    names in its examples."""
    servers: dict[str, list[Any]] = {}
    for svc in config.services.values():
        if svc.local:
            servers.setdefault(svc.base_url, []).append(svc)
    parts = []
    for url, services in servers.items():
        text = local_help.get(url)
        start = text.find("\n## ") if text else -1
        if start < 0:
            names = ", ".join(f"`{svc.id}`" for svc in services)
            parts.append(f"## {services[0].who}: {names}\n\nIts server ({url}) is not answering right now, "
                         "so its manual can't be shown.\n")
            continue
        text = text[start + 1:].replace(url, f"{base_url}/v1").replace(url.removesuffix("/v1"), base_url)
        for svc in services:
            text = re.sub(rf"(?<![\w/.-]){re.escape(svc.model)}(?![\w/.-])", svc.id, text)
        parts.append(text)
    return "\n".join(parts)


def tilde(path: Any) -> str:
    """A path as the manual shows it: under the home folder as ~ (no user name on the page)."""
    text, home = str(path), str(Path.home())
    return "~" + text[len(home):] if text == home or text.startswith(home + "/") else text


def to_html(text: str, base_url: str, live: bool = True) -> str:
    """The manual as a page with a menu of its sections; the contents line is left to the Markdown.
    `live`: served by Tokenia, so the header shows its local models' status from /health."""

    text = re.sub(r"^\*\*Contents:\*\*.*\n\n", "", text, count=1, flags=re.MULTILINE)
    md = markdown.Markdown(extensions=["tables", "fenced_code", "toc"], extension_configs={"toc": {
        "permalink": "#", "permalink_class": "anchor", "permalink_leading": True, "toc_depth": "2-3"}})
    body = re.sub(r'(<h1[^>]*>)<a class="anchor"[^>]*>#</a>', r"\1", md.convert(text), count=1)
    nav = "\n".join(f'<a class="l{level}" href="#{anchor}">{html.escape(html.unescape(name))}</a>'
                    for level, anchor, name in headings(md.toc_tokens))
    page = (PAGE.replace("@@BASE@@", html.escape(base_url)).replace("@@NAV@@", nav)
            .replace("@@BODY@@", body))
    if live:
        return page
    return (page.replace("status(); setInterval(status, 5000);", "")  # the website: no Tokenia behind it
            .replace('<span class="brand">Tokenia</span>', '<a class="brand" href="../">Tokenia</a>'))


def headings(tokens: list[dict[str, Any]]) -> list[tuple[int, str, str]]:
    found = []
    for token in tokens:
        if token["level"] in (2, 3):
            found.append((token["level"], token["id"], token["name"]))
        found += headings(token["children"])
    return found


def wants_html(accept: str) -> bool:
    return "text/html" in accept

