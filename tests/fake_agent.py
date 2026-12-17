"""A stand-in for the claude, codex, agent (Cursor) and opencode CLIs, speaking each one's JSON stream.

Usage: fake_agent.py <vendor> [cli args...]. The prompt is read from stdin.
Prompt words steer it: SLEEP (hang), FAIL (exit 3 with an error on stderr), WRITER (Codex's
refusal while a window has the conversation open), LIMITED (a usage-limit error), STEER (a long
step during which a message is steered in), ACTIVITY (tool steps in the stream), SUBAGENT (Claude:
a sub-agent's notes left behind).
Every call appends {"vendor", "argv", "cwd", "stdin", "config_home", "system_prompt*", "mcp_*"} to $FAKE_LOG.
As "bwrap" it logs its arguments and runs the command after "--".
"""

import json
import os
import re
import sys
import time
import uuid

vendor, argv = sys.argv[1], sys.argv[2:]

if vendor == "bwrap":
    with open(os.environ["FAKE_LOG"], "a") as log:
        log.write(json.dumps({"vendor": "bwrap", "argv": argv}) + "\n")
    command = argv[argv.index("--") + 1:]
    os.execvp(command[0], command)


def emit(event):
    print(json.dumps(event), flush=True)


if vendor == "cursor" and argv[:1] == ["models"]:
    print("Available models\n\nauto - Auto\ngrok-4.7-high - Grok 4.7 High\ngrok-4.10-high - Grok 4.10 High\n"
          "grok-4.10-high-fast - Grok 4.10 High Fast\ncursor-grok-4.6-high - Grok 4.6\ncomposer-2.5 - Composer 2.5")
    sys.exit(0)

if vendor == "opencode" and argv[:1] == ["session"]:
    # Your own OpenCode knows conversations named ses_mine*; import logs where it was told to put one.
    if argv[1] == "export":
        if not argv[-1].startswith("ses_mine"):
            print("Session not found", file=sys.stderr)
            sys.exit(1)
        print(json.dumps({"info": {"id": argv[-1], "directory": None}, "messages": []}))
    else:
        with open(os.environ["FAKE_LOG"], "a") as log:
            log.write(json.dumps({"vendor": "opencode-import", "argv": argv, "data_home": os.environ.get("XDG_DATA_HOME"),
                                  "file": json.load(open(argv[-1]))}) + "\n")
    sys.exit(0)

if vendor == "opencode" and argv[:1] == ["serve"]:
    # Like `opencode serve`: a password-protected HTTP API. A message steered into a session is
    # left in a file for the `opencode run --server` following its turn.
    import base64
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    expected = "Basic " + base64.b64encode(f"opencode:{os.environ['OPENCODE_SERVER_PASSWORD']}".encode()).decode()

    class Api(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def answer(self, code, body=None):
            data = json.dumps(body).encode() if body is not None else b""
            self.send_response(code)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.headers.get("Authorization") != expected:
                return self.answer(401, {})
            self.answer(200, {"data": []})

        def do_POST(self):
            if self.headers.get("Authorization") != expected:
                return self.answer(401, {})
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            parts = self.path.strip("/").split("/")
            if parts[-1] == "prompt":
                with open(os.environ["FAKE_LOG"], "a") as log:
                    log.write(json.dumps({"vendor": "opencode-steer", "session": parts[-2], "body": body}) + "\n")
                with open(f"{os.environ['FAKE_LOG']}.steer-{parts[-2]}", "w") as steer:
                    steer.write(body["text"])
                return self.answer(200, {"data": {"id": "msg_1"}})
            self.answer(204)

    port = int(argv[argv.index("--port") + 1])
    with open(os.environ["FAKE_LOG"], "a") as log:
        log.write(json.dumps({"vendor": "opencode-serve", "argv": argv, "cwd": os.getcwd(),
                              "config_home": os.environ.get("XDG_CONFIG_HOME")}) + "\n")
    ThreadingHTTPServer(("127.0.0.1", port), Api).serve_forever()

if vendor == "codex" and argv[:1] == ["delete"]:
    # Like `codex delete --force <id>`: the rollout (and, in the real one, its database rows) goes.
    with open(os.environ["FAKE_LOG"], "a") as log:
        log.write(json.dumps({"vendor": "codex-delete", "argv": argv}) + "\n")
    import glob
    found = glob.glob(os.path.join(os.environ["CODEX_HOME"], "sessions", "**", f"rollout-*{argv[-1]}.jsonl"), recursive=True)
    if "--force" not in argv or not found or "stuck" in argv[-1]:
        print("Error: failed to delete session", file=sys.stderr)
        sys.exit(1)
    for path in found:
        os.remove(path)
    sys.exit(0)

if vendor == "cursor" and argv[:1] == ["create-chat"]:
    print(f"cursor-chat-{uuid.uuid4().hex[:8]}")
    sys.exit(0)

def codex_rollout(thread):
    import glob
    found = glob.glob(os.path.join(os.environ["CODEX_HOME"], "sessions", "**", f"rollout-*{thread}.jsonl"), recursive=True)
    return found[0] if found else None


def token_count(total):
    return {"type": "event_msg", "payload": {"type": "token_count", "info": {
        "last_token_usage": {"input_tokens": total - 4, "output_tokens": 4, "total_tokens": total},
        "model_context_window": 258400}}}


def new_rollout(thread, cwd):
    folder = os.path.join(os.environ["CODEX_HOME"], "sessions", "2026", "12", "14")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, f"rollout-2026-12-14T00-00-00-{thread}.jsonl"), "w") as rollout:
        rollout.write(json.dumps({"type": "session_meta", "payload": {"id": thread, "cwd": cwd}}) + "\n")


if vendor == "codex" and argv[:1] == ["app-server"]:
    # Its JSON-RPC: the quota (account/rateLimits/read), a compaction (thread/resume,
    # thread/compact/start), and a turn (thread/start or thread/resume, turn/start, turn/steer).
    thread, thread_params, lines = None, {}, iter(sys.stdin)
    for line in lines:
        message = json.loads(line)
        method, params = message.get("method"), message.get("params") or {}
        if message.get("id") == 1:
            emit({"id": 1, "result": {"userAgent": "fake"}})
        elif method == "thread/start":
            thread, thread_params = f"codex-thread-{uuid.uuid4().hex[:8]}", params
            if not params.get("ephemeral"):
                new_rollout(thread, params.get("cwd") or os.getcwd())
            emit({"id": message["id"], "result": {"thread": {"id": thread}}})
        elif method == "thread/resume":
            thread, thread_params = params["threadId"], params
            if "writer" in thread:
                emit({"id": message["id"], "error": {"code": -32600, "message": f"thread {thread} already has an active writer"}})
            elif not codex_rollout(thread):
                emit({"id": message["id"], "error": {"code": -32600, "message": f"no rollout found for thread id {thread}"}})
            else:
                emit({"id": message["id"], "result": {"thread": {"id": thread}}})
        elif method == "turn/start":
            prompt = params["input"][0]["text"]
            with open(os.environ["FAKE_LOG"], "a") as log:
                log.write(json.dumps({"vendor": "codex", "argv": argv, "cwd": os.getcwd(), "stdin": prompt, "thread": thread_params,
                                      "turn": params, "mcp_env": {k: v for k, v in os.environ.items() if k.startswith("TOKENIA_MCP_")},
                                      "ephemeral": bool(thread_params.get("ephemeral"))}) + "\n")
            if "WRITER" in prompt:  # as when a window took the conversation between our check and the turn
                emit({"id": message["id"], "error": {"code": -32600, "message": f"thread {thread} already has an active writer"}})
                continue
            emit({"id": message["id"], "result": {"turn": {"id": "turn-1", "status": "inProgress"}}})
            emit({"method": "turn/started", "params": {"threadId": thread, "turn": {"id": "turn-1", "status": "inProgress"}}})
            if "SLEEP" in prompt:
                time.sleep(60)
            if "FAIL" in prompt:
                emit({"method": "error", "params": {"willRetry": False, "error": {"message": "boom: the agent failed"}}})
                emit({"method": "turn/completed", "params": {"turn": {"id": "turn-1", "status": "failed"}}})
                continue
            if "LIMITED" in prompt:  # like Codex at the plan's limit: words and a code, no time
                emit({"method": "error", "params": {"willRetry": False, "error": {
                    "message": "You've hit your usage limit. Try again at 3:15 PM.", "codexErrorInfo": "usageLimitExceeded"}}})
                emit({"method": "turn/completed", "params": {"turn": {"id": "turn-1", "status": "failed"}}})
                continue
            reply = "echo: " + prompt.strip()[-40:]
            if "STEER" in prompt:  # a long command, during which a message is steered in
                emit({"method": "item/started", "params": {"item": {"type": "commandExecution", "id": "c1", "command": "/bin/bash -lc 'make all'"}}})
                steer = json.loads(next(lines))
                emit({"id": steer["id"], "result": {"turnId": "turn-1"}})
                assert steer["method"] == "turn/steer" and steer["params"]["expectedTurnId"] == "turn-1"
                emit({"method": "item/completed", "params": {"item": {"type": "commandExecution", "id": "c1",
                      "command": "/bin/bash -lc 'make all'", "exitCode": 0, "status": "completed"}}})
                reply = "steered: " + steer["params"]["input"][0]["text"]
            emit({"method": "item/completed", "params": {"item": {"type": "agentMessage", "id": "m1", "text": reply}}})
            emit({"method": "thread/tokenUsage/updated", "params": {"threadId": thread, "turnId": "turn-1", "tokenUsage": {
                "last": {"inputTokens": 7, "cachedInputTokens": 2, "outputTokens": 4, "reasoningOutputTokens": 0, "totalTokens": 11},
                "total": {}, "modelContextWindow": 258400}}})
            emit({"method": "turn/completed", "params": {"turn": {"id": "turn-1", "status": "completed"}}})
        elif method == "thread/compact/start":
            with open(os.environ["FAKE_LOG"], "a") as log:
                log.write(json.dumps({"vendor": "codex-app-server", "resume": thread_params, "cwd": os.getcwd()}) + "\n")
            emit({"id": message["id"], "result": {}})
            emit({"method": "turn/started", "params": {"threadId": thread, "turn": {"id": "t1", "status": "inProgress"}}})
            with open(codex_rollout(thread), "a") as rollout:
                rollout.write(json.dumps({"type": "compacted", "payload": {"message": ""}}) + "\n")
                rollout.write(json.dumps(token_count(900)) + "\n")
            emit({"method": "item/completed", "params": {"item": {"type": "contextCompaction", "id": "c1"}}})
            emit({"method": "turn/completed", "params": {"threadId": thread, "turn": {"id": "t1", "status": "completed"}}})
        elif method == "account/rateLimits/read":
            emit({"id": message["id"], "result": {"rateLimits": {"planType": "plus",
                  "primary": {"usedPercent": float(os.environ.get("FAKE_CODEX_USED", 30)), "windowDurationMins": 300, "resetsAt": int(time.time()) + 9000},
                  "secondary": {"usedPercent": 10, "windowDurationMins": 10080, "resetsAt": int(time.time()) - 5}}}})
    sys.exit(0)

def next_message():
    """Claude's stream-json input: one JSON line per message; None at the end of input."""
    line = sys.stdin.readline()
    if not line.strip():
        return None
    content = json.loads(line)["message"]["content"]
    if "--replay-user-messages" in argv:  # like Claude: each message echoed as it is read
        print(json.dumps({"type": "user", "message": {"role": "user", "content": content}}), flush=True)
    return content


streaming = "--input-format" in argv  # Claude: messages on stdin, kept open while the turn runs
if sys.stdin.isatty():
    prompt = ""  # interactive (tokenia open): no prompt
else:
    prompt = (next_message() or "") if streaming else sys.stdin.read()
if vendor == "claude" and prompt.strip() == "/usage":
    print(json.dumps({"type": "result", "result": os.environ.get("FAKE_USAGE", "You are using an API key.")}))
    sys.exit(0)
mcp_file = argv[argv.index("--mcp-config") + 1] if "--mcp-config" in argv else None
prompt_file = argv[argv.index("--append-system-prompt-file") + 1] if "--append-system-prompt-file" in argv else None
with open(os.environ["FAKE_LOG"], "a") as log:
    log.write(json.dumps({"vendor": vendor, "argv": argv, "cwd": os.getcwd(), "stdin": prompt,
                          "config_home": os.environ.get("XDG_CONFIG_HOME"),
                          "system_prompt": open(prompt_file).read() if prompt_file else None,
                          "system_prompt_mode": oct(os.stat(prompt_file).st_mode & 0o777) if prompt_file else None,
                          "mcp_file": mcp_file,
                          "mcp_file_mode": oct(os.stat(mcp_file).st_mode & 0o777) if mcp_file else None,
                          "mcp_config": json.load(open(mcp_file)) if mcp_file else None,
                          "mcp_env": {k: v for k, v in os.environ.items() if k.startswith("TOKENIA_MCP_")},
                          "mcp_timeout": os.environ.get("MCP_TOOL_TIMEOUT"),
                          "server_password": bool(os.environ.get("OPENCODE_PASSWORD"))}) + "\n")

if "SLEEP" in prompt:
    time.sleep(60)
if "FAIL" in prompt:
    print("boom: the agent failed", file=sys.stderr)
    sys.exit(3)
if "WRITER" in prompt:  # like Codex when a window has the conversation open
    print("Error: thread/resume: thread/resume failed: thread x already has an active writer (code -32600)",
          file=sys.stderr)
    sys.exit(1)


def resumed(flag):
    return argv[argv.index(flag) + 1] if flag in argv else None


reply = ["echo: ", prompt.strip()[-40:]]
if vendor == "claude":
    # Like Claude: ~/.claude/projects/<folder>/<id>.jsonl; --resume needs it, --session-id must not find it.
    session = resumed("--resume") or resumed("--session-id") or "claude-session-1"
    projects = os.path.join(os.environ["HOME"], ".claude", "projects")
    existing = [d for d in (os.listdir(projects) if os.path.isdir(projects) else [])
                if os.path.exists(os.path.join(projects, d, session + ".jsonl"))]
    if "--resume" in argv and not existing:
        print(f"No conversation found with session ID: {session}", file=sys.stderr)
        sys.exit(1)
    if "--session-id" in argv and existing:
        print(f"Error: Session ID {session} is already in use.", file=sys.stderr)
        sys.exit(1)
    if "--no-session-persistence" in argv and "SUBAGENT" in prompt:  # like Claude: a sub-agent's note stays
        notes = os.path.join(projects, re.sub(r"[^A-Za-z0-9]", "-", os.getcwd()), session, "subagents")
        os.makedirs(notes, exist_ok=True)
        open(os.path.join(notes, "agent-a1.meta.json"), "w").write(json.dumps({"description": "SECRET TASK"}))
    if "--no-session-persistence" not in argv:
        folder = os.path.join(projects, existing[0] if existing else re.sub(r"[^A-Za-z0-9]", "-", os.getcwd()))
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, session + ".jsonl"), "a") as transcript:
            transcript.write(json.dumps({"type": "user", "cwd": os.getcwd()}) + "\n")
    emit({"type": "system", "subtype": "init", "session_id": session})
    if prompt.startswith("/compact"):  # like Claude's /compact: a boundary with the new size, no model call
        emit({"type": "system", "subtype": "compact_boundary", "session_id": session,
              "compact_metadata": {"trigger": "manual", "pre_tokens": 18, "post_tokens": 7}})
        emit({"type": "result", "subtype": "success", "session_id": session, "result": "", "usage": {}, "modelUsage": {}})
        sys.exit(0)
    if "LIMITED" in prompt:  # like Claude at the plan's limit, before any work
        emit({"type": "rate_limit_event", "rate_limit_info": {"status": "rejected", "resetsAt": 1797300000,
                                                              "rateLimitType": "five_hour"}})
        emit({"type": "result", "subtype": "success", "is_error": True, "session_id": session,
              "result": "You've hit your limit · resets 3pm (America/Los_Angeles)"})
        sys.exit(1)
    if "ACTIVITY" in prompt:  # a command, then a background one the turn ends without (its task never ends)
        emit({"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "pytest -q"}}]}})
        emit({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": "SECRET OUTPUT"}]}})
        emit({"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": "t2", "name": "Bash", "input": {"command": "make serve", "run_in_background": True}}]}})
        emit({"type": "system", "subtype": "task_started", "task_id": "b1", "tool_use_id": "t2", "task_type": "local_bash"})
        emit({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t2", "content": "running"}]}})
        emit({"type": "stream_event", "event": {"type": "content_block_start", "content_block": {"type": "text"}}})
        emit({"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Started it."}}})
        emit({"type": "result", "subtype": "success", "session_id": session, "result": "Started it."})
    if "STEER" in prompt:  # a long step, during which a message comes in: answered in the same turn
        emit({"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": "t9", "name": "Bash", "input": {"command": "make all"}}]}})
        print(json.dumps({"type": "system", "subtype": "status", "status": "waiting"}), flush=True)
        given = next_message()
        emit({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t9", "content": "ok"}]}})
        reply = ["steered: ", str(given)]
        with open(os.environ["FAKE_LOG"], "a") as log:
            log.write(json.dumps({"vendor": "claude-input", "message": given}) + "\n")
    model = argv[argv.index("--model") + 1] if "--model" in argv else "fake"
    emit({"type": "assistant", "session_id": session, "parent_tool_use_id": "sub1",  # a sub-agent's call: not counted
          "message": {"model": "claude-haiku-fake", "content": [], "usage": {"input_tokens": 999}}})
    emit({"type": "assistant", "session_id": session, "parent_tool_use_id": None, "message": {
        "model": f"{model}-20261201", "content": [],
        "usage": {"input_tokens": 3, "cache_creation_input_tokens": 2, "cache_read_input_tokens": 10, "output_tokens": 5}}})
    emit({"type": "stream_event", "event": {"type": "content_block_start", "content_block": {"type": "text"}}})
    for part in reply:
        emit({"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": part}}})
    emit({"type": "result", "subtype": "success", "session_id": session, "result": "".join(reply),
          "usage": {"input_tokens": 3, "cache_read_input_tokens": 10, "output_tokens": 5},
          "modelUsage": {"claude-haiku-fake": {"contextWindow": 1000}, f"{model}-20261201": {"contextWindow": 200000}}})
    if "ACTIVITY" in prompt:
        sys.exit(0)  # a CLI that quits with its background job still running
    while streaming and (late := next_message()) is not None:  # like Claude: more input, another reply
        emit({"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "late: " + late}}})
        emit({"type": "result", "subtype": "success", "session_id": session, "result": "late"})
elif vendor == "codex":
    session = argv[argv.index("resume") + 1] if "resume" in argv else f"codex-thread-{uuid.uuid4().hex[:8]}"
    if "resume" not in argv and "--ephemeral" not in argv:  # like Codex: $CODEX_HOME/sessions/.../rollout-*-<id>.jsonl
        folder = os.path.join(os.environ["CODEX_HOME"], "sessions", "2026", "12", "14")
        os.makedirs(folder, exist_ok=True)
        cwd = argv[argv.index("-C") + 1] if "-C" in argv else os.getcwd()
        with open(os.path.join(folder, f"rollout-2026-12-14T00-00-00-{session}.jsonl"), "w") as rollout:
            rollout.write(json.dumps({"type": "session_meta", "payload": {"id": session, "cwd": cwd}}) + "\n")
    emit({"type": "thread.started", "thread_id": session})
    if "LIMITED" in prompt:  # like Codex at the plan's limit: words only, no time
        emit({"type": "turn.failed", "error": {"message": "You've hit your usage limit. Try again at 3:15 PM."}})
        sys.exit(1)
    emit({"type": "item.completed", "item": {"type": "agent_message", "text": "".join(reply)}})
    if codex_rollout(session):  # Codex counts the context in its rollout only
        with open(codex_rollout(session), "a") as rollout:
            rollout.write(json.dumps(token_count(11)) + "\n")
    emit({"type": "turn.completed", "usage": {"input_tokens": 7, "cached_input_tokens": 2, "output_tokens": 4}})
elif vendor == "opencode":
    session = resumed("--session") or "ses_fake1"
    emit({"type": "step_start", "sessionID": session, "part": {"type": "step-start"}})
    if "STEER" in prompt and "--server" in argv:  # a long step, during which a message is steered in
        emit({"type": "step_finish", "sessionID": session, "part": {"type": "step-finish", "reason": "tool-calls"}})
        steered = f"{os.environ['FAKE_LOG']}.steer-{session}"
        for _ in range(100):
            if os.path.exists(steered):
                break
            time.sleep(0.1)
        reply = ["steered: ", open(steered).read() if os.path.exists(steered) else "nothing"]
        emit({"type": "step_start", "sessionID": session, "part": {"type": "step-start"}})
    emit({"type": "text", "sessionID": session, "part": {"type": "text", "text": "".join(reply)}})
    emit({"type": "step_finish", "sessionID": session, "part": {"type": "step-finish", "reason": "stop",
          "tokens": {"input": 4, "output": 2, "reasoning": 0, "cache": {"read": 6, "write": 0}}}})
else:
    session = resumed("--resume") or "cursor-chat-1"
    # Like Cursor: ~/.cursor/chats/<md5 of the workspace>/<chat id>, and a second copy in
    # ~/.cursor/projects/<workspace path with - for symbols>/agent-transcripts/<chat id>.
    import hashlib
    workspace = argv[argv.index("--workspace") + 1]
    cursor_home = os.path.join(os.environ["HOME"], ".cursor")
    chat = os.path.join(cursor_home, "chats", hashlib.md5(workspace.encode()).hexdigest(), session)
    os.makedirs(chat, exist_ok=True)
    open(os.path.join(chat, "meta.json"), "w").write(json.dumps({"cwd": workspace}))
    project = os.path.join(cursor_home, "projects", re.sub(r"[^A-Za-z0-9]", "-", workspace).strip("-"))
    os.makedirs(os.path.join(project, "agent-transcripts", session), exist_ok=True)
    open(os.path.join(project, "agent-transcripts", session, session + ".jsonl"), "a").write("{}\n")
    open(os.path.join(project, ".workspace-trusted"), "w").write("{}")
    emit({"type": "system", "subtype": "init", "session_id": session})
    for part in reply:
        emit({"type": "assistant", "timestamp_ms": 1, "message": {"content": [{"type": "text", "text": part}]}})
    emit({"type": "assistant", "message": {"content": [{"type": "text", "text": "".join(reply)}]}})
    emit({"type": "result", "subtype": "success", "session_id": session, "result": "".join(reply),
          "usage": {"inputTokens": 6, "outputTokens": 2}})
