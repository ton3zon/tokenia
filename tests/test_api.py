"""API tests against fake CLIs."""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tokenia.app import create_app
from tokenia.config import load_config
from tokenia.peers import owner as real_owner  # before the autouse fixture stands in for it


def sse_data(text: str) -> list:
    return [line[6:] for line in text.splitlines() if line.startswith("data: ")]


def wait_done(client, response_id, seconds=10):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        body = client.get(f"/v1/responses/{response_id}").json()
        if body["status"] in ("completed", "failed", "cancelled"):
            return body
        time.sleep(0.05)
    raise AssertionError(f"{response_id} did not finish")


def test_models_resolve_patterns(env):
    data = {m["id"]: m for m in env.client.get("/v1/models").json()["data"]}
    assert data["codex"]["model"] == "gpt-6.10-sol"  # gpt-7-sol is hidden
    assert data["codex-flash"]["model"] == "gpt-6-luna"
    assert data["codex-max"]["model"] == "gpt-6.3-astra" and data["claude-max"]["model"] == "fable"
    assert data["cursor"]["model"] == "grok-4.10-high"
    assert data["claude"]["model"] == "opus" and data["claude"]["effort"] == "high"
    # No alpha.toml or beta.toml here, so the OpenCode models built on their chat models are missing.
    remote = {"opencode-free", "opencode-pro", "opencode-flash"}
    assert all(m["status"] == "ready" for k, m in data.items() if m["type"] == "agent" and k not in remote)
    assert all(data[k]["status"] == "unavailable" for k in remote) and data["opencode-local"]["status"] == "ready"
    health = env.client.get("/health").json()
    assert health["status"] == "ok" and health["models"]["cursor-flash"] == "ready"


def test_help_markdown_and_html(env):
    md = env.client.get("/help.md")
    assert md.headers["content-type"].startswith("text/markdown")
    assert "| `codex` | agent | codex CLI | `gpt-6.10-sol` |" in md.text
    page = env.client.get("/help", headers={"accept": "text/html"})
    assert page.text.startswith("<!DOCTYPE html>") and "<table>" in page.text
    nav = page.text.split("<nav>")[1].split("</nav>")[0]
    assert '<a class="l2" href="#endpoints">Endpoints</a>' in nav and "Contents:" not in page.text
    targets = set(re.findall(r'href="#([^"]+)"', nav))
    assert targets and targets <= set(re.findall(r'<h[23] id="([^"]+)"', page.text))


def test_clients_outside_allowed_networks_are_refused(env):
    with TestClient(create_app(env.config), client=("10.1.2.3", 1)) as outsider:
        response = outsider.get("/health")
    assert response.status_code == 403
    assert response.json()["error"]["type"] == "permission_error"


LAPTOP_KEY = "tk-laptop-0123456789abcdefghij"


@pytest.mark.parametrize("address", ["192.168.1.50", "100.101.1.2", "fd7a:115c:a1e0::1"])
def test_home_network_and_tailscale_need_a_key(env, address):
    config = replace(env.config, api_keys={LAPTOP_KEY: "laptop"})
    with TestClient(create_app(config), client=(address, 1)) as remote:
        missing = remote.get("/v1/models")
        wrong = remote.get("/v1/models", headers={"authorization": "Bearer tk-wrong-0123456789abcdefghij"})
        bearer = remote.get("/v1/models", headers={"authorization": f"Bearer {LAPTOP_KEY}"})
        header = remote.get("/v1/models", headers={"x-api-key": LAPTOP_KEY})
        manual, health = remote.get("/help.md"), remote.get("/health")
    assert missing.status_code == wrong.status_code == 401
    assert missing.json()["error"]["type"] == "authentication_error"
    assert "API key is required" in missing.json()["error"]["message"]
    assert wrong.json()["error"]["message"] == "invalid API key"
    assert missing.headers["www-authenticate"] == "Bearer"
    assert bearer.status_code == header.status_code == manual.status_code == health.status_code == 200


def test_this_machine_needs_no_key(env):
    config = replace(env.config, api_keys={LAPTOP_KEY: "laptop"})
    with TestClient(create_app(config), client=("127.0.0.1", 1)) as local:
        assert local.get("/v1/models").status_code == 200


def test_keys_file(tmp_path):
    (tmp_path / "keys.toml").write_text(f'laptop = "{LAPTOP_KEY}"\nphone = "tk-phone-0123456789abcdefghij"\n')
    config = load_config(tmp_path / "config.toml")
    assert config.key_name(LAPTOP_KEY) == "laptop" and config.key_name("tk-nope") is None
    assert config.needs_key("192.168.1.5") and not config.needs_key("127.0.0.1")
    (tmp_path / "keys.toml").write_text('laptop = "short"\n')
    with pytest.raises(ValueError, match="at least 20"):
        load_config(tmp_path / "config.toml")


def test_port_override_and_slot_count(tmp_path):
    config = load_config(tmp_path / "config.toml", port=8000)
    assert config.port == 8000 and config.opencode.base_url == "http://127.0.0.1:8000/v1"
    for bad in ("0", "0.5", "true"):
        (tmp_path / "config.toml").write_text(f"[agents]\nmax_concurrent = {bad}\n")
        with pytest.raises(ValueError, match="whole number"):
            load_config(tmp_path / "config.toml")


def test_startup_clears_leftover_run_folders_and_keeps_the_database_private(env):
    leftover = env.config.tmp_dir / "resp_old-private"
    leftover.mkdir()
    (leftover / "mcp.json").write_text("{}")
    with TestClient(create_app(env.config), client=("127.0.0.1", 1)):
        assert not leftover.exists()
    for name in ("tokenia.db", "tokenia.db-wal", "tokenia.db-shm"):
        path = env.config.root / name
        assert not path.exists() or path.stat().st_mode & 0o077 == 0, name


def test_startup_refuses_a_data_folder_that_isnt_its_own(env, tmp_path):
    root = tmp_path / "somebody"
    (root / "tmp").mkdir(parents=True)
    (root / "tmp" / "keep.txt").write_text("theirs")
    (root / "notes.txt").write_text("theirs")
    with pytest.raises(RuntimeError, match="notes.txt"):
        with TestClient(create_app(replace(env.config, root=root))):
            pass
    assert (root / "tmp" / "keep.txt").exists()
    (root / "notes.txt").unlink()  # only Tokenia's own folders left (log/ and tmp/ of a first start): fine
    with TestClient(create_app(replace(env.config, root=root)), client=("127.0.0.1", 1)):
        assert not (root / "tmp" / "keep.txt").exists()


def test_headless_chat_runs_in_a_throwaway_folder(env):
    r = env.client.post("/v1/chat/completions", json={
        "model": "claude-flash",
        "messages": [{"role": "system", "content": "Be terse."}, {"role": "user", "content": "hello"}],
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["choices"][0]["message"]["content"] == "echo: hello"
    assert body["usage"]["prompt_tokens"] == 13
    call = env.calls()[-1]
    assert call["cwd"].startswith(str(env.config.tmp_dir))
    assert call["system_prompt"] == "Be terse." and call["system_prompt_mode"] == "0o600"
    assert ["--model", "haiku"] == call["argv"][call["argv"].index("--model"):][:2]
    assert not list(env.config.tmp_dir.iterdir())  # removed afterwards


def test_headless_chat_with_workspace_transcript_and_stream(env):
    r = env.client.post("/v1/chat/completions", json={
        "model": "cursor-flash", "stream": True, "stream_options": {"include_usage": True},
        "workspace": str(env.workspace), "scope": [str(env.tmp / "extra")], "extra_access": "yolo",
        "messages": [{"role": "user", "content": "one"}, {"role": "assistant", "content": "two"},
                     {"role": "user", "content": "three"}],
    })
    chunks = sse_data(r.text)
    assert chunks[-1] == "[DONE]"
    events = [json.loads(c) for c in chunks[:-1]]
    text = "".join(e["choices"][0]["delta"].get("content", "") for e in events if e["choices"])
    assert text.startswith("echo: ")
    assert events[-1]["usage"]["completion_tokens"] == 2
    call = env.calls()[-1]
    assert call["cwd"] == str(env.workspace)
    assert "[assistant]\ntwo" in call["stdin"] and call["stdin"].rstrip().endswith("Reply to the last user message.")
    assert "--yolo" in call["argv"] and str(env.tmp / "extra") in call["argv"]


def test_agent_failure_is_502_with_the_agents_error(env):
    r = env.client.post("/v1/chat/completions", json={"model": "codex", "messages": [{"role": "user", "content": "FAIL"}]})
    assert r.status_code == 502
    assert "boom" in r.json()["error"]["message"]


def test_timeout_is_504(env):
    r = env.client.post("/v1/chat/completions", json={
        "model": "claude", "timeout_seconds": 0.5, "messages": [{"role": "user", "content": "SLEEP"}]})
    assert r.status_code == 504
    assert r.json()["error"]["type"] == "timeout_error"


def test_bad_requests(env):
    c = env.client
    assert c.post("/v1/chat/completions", json={"model": "nope", "messages": [{"role": "user", "content": "x"}]}).json()["error"]["param"] == "model"
    r = c.post("/v1/chat/completions", json={"model": "claude", "messages": [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]})
    assert r.status_code == 400 and "text only" in r.json()["error"]["message"]
    r = c.post("/v1/chat/completions", json={"model": "claude", "extra_access": "root", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 400 and r.json()["error"]["param"] == "extra_access"
    r = c.post("/v1/sessions", json={"vendor": "claude", "workspace": "/definitely/missing"})
    assert r.status_code == 400 and r.json()["error"]["param"] == "workspace"
    assert c.get("/v1/nothing").status_code == 404


def test_session_turns_resume_the_cli_session(env):
    c = env.client
    created = c.post("/v1/sessions", json={
        "vendor": "codex", "name": "proj", "workspace": str(env.workspace),
        "scope": [str(env.tmp / "extra"), str(env.workspace)], "instructions": "Use tabs."})
    assert created.status_code == 201, created.text
    session = created.json()
    assert session["scope"] == [str(env.tmp / "extra")]
    assert c.post("/v1/sessions", json={"vendor": "codex", "name": "proj", "workspace": str(env.workspace)}).status_code == 409

    # Codex can't name a conversation before a turn: making the session opened it with a short one.
    native = session["backend_session_id"]
    assert session["id"] == f"codex:{native}" and native.startswith("codex-thread-")
    opening = env.calls()[-1]
    assert opening["stdin"].startswith("Tokenia opened this conversation") and opening["argv"] == ["app-server"]
    assert "threadId" not in opening["thread"] and not opening["ephemeral"]  # a new thread, kept
    assert opening["thread"]["model"] == opening["turn"]["model"] == "gpt-6-luna"  # the fast model

    first = c.post("/v1/responses", json={"model": "codex-flash", "conversation": "proj", "input": "first"}).json()
    assert first["status"] == "completed" and first["output"][0]["content"][0]["text"].endswith("first")
    assert first["conversation"] == {"id": session["id"]}

    second = c.post("/v1/responses", json={"model": "codex", "conversation": {"id": session["id"]},
                                           "input": [{"role": "user", "content": [{"type": "input_text", "text": "second"}]}]})
    assert second.json()["status"] == "completed"
    calls = env.calls()
    assert calls[-2]["stdin"] == "[Instructions]\nUse tabs.\n\n[Request]\nfirst"
    # Turns run on Codex's app server (they take messages mid-turn): the thread resumed in the workspace.
    last = calls[-1]
    assert last["argv"][0] == "app-server" and last["thread"]["threadId"] == native
    assert last["thread"]["cwd"] == last["turn"]["cwd"] == str(env.workspace)
    assert last["thread"]["model"] == last["turn"]["model"] == "gpt-6.10-sol"
    assert last["thread"]["sandbox"] == "workspace-write" and last["turn"]["approvalPolicy"] == "never"
    assert last["turn"]["sandboxPolicy"] == {"type": "workspaceWrite", "writableRoots": [str(env.tmp / "extra")]}
    assert calls[-1]["stdin"] == "second"  # instructions unchanged: nothing resent

    c.patch("/v1/sessions/proj", json={"instructions": "Use spaces."})
    c.post("/v1/responses", json={"model": "codex", "conversation": "proj", "input": "third"})
    c.post("/v1/responses", json={"model": "codex", "conversation": "proj", "input": "fourth"})
    third, fourth = env.calls()[-2:]
    assert third["stdin"] == "[Updated instructions: these replace any earlier ones]\nUse spaces.\n\n[Request]\nthird"
    assert fourth["stdin"] == "fourth"  # sent once, then the thread has it
    assert c.post("/v1/responses", json={"model": "codex", "conversation": "proj", "input": "x",
                                         "tools": []}).status_code == 400  # the session's, like its workspace

    wrong = c.post("/v1/responses", json={"model": "claude", "conversation": "proj", "input": "x"})
    assert wrong.status_code == 400 and wrong.json()["error"]["param"] == "model"
    assert c.post("/v1/responses", json={"model": "codex", "conversation": "proj", "input": "x",
                                         "workspace": str(env.workspace)}).status_code == 400

    patched = c.patch("/v1/sessions/proj", json={"instructions": None, "name": "proj2"}).json()
    assert patched["instructions"] is None and patched["name"] == "proj2"
    assert [s["name"] for s in c.get("/v1/sessions").json()["data"]] == ["proj2"]
    assert c.delete("/v1/sessions/proj2").json()["deleted"] is True
    assert c.get("/v1/sessions/proj2").status_code == 404


def test_background_turn_busy_cancel_and_stored_result(env):
    c = env.client
    sid = c.post("/v1/sessions", json={"vendor": "claude", "workspace": str(env.workspace)}).json()["id"]
    slow = c.post("/v1/responses", json={"model": "claude", "conversation": sid, "input": "SLEEP", "background": True}).json()
    assert slow["status"] in ("queued", "in_progress") and slow["background"] is True
    busy = c.post("/v1/responses", json={"model": "claude", "conversation": sid, "input": "again"})
    assert busy.status_code == 409 and busy.json()["error"]["code"] == "session_busy"
    assert c.delete(f"/v1/sessions/{sid}").status_code == 409
    cancelled = c.post(f"/v1/responses/{slow['id']}/cancel").json()
    assert cancelled["status"] == "cancelled"

    done = c.post("/v1/responses", json={"model": "claude-flash", "conversation": sid, "input": "later", "background": True}).json()
    final = wait_done(c, done["id"])
    assert final["status"] == "completed" and final["output"][0]["content"][0]["text"] == "echo: later"
    row = c.app.state.tokenia.store.get_response(done["id"])
    assert row["output_text"] == "echo: later" and row["expires_at"] > row["completed_at"]

    # After the run leaves memory, the stored result still streams.
    c.app.state.tokenia.runs.runs.pop(done["id"])
    replay = [json.loads(d) for d in sse_data(c.get(f"/v1/responses/{done['id']}?stream=true").text)]
    assert [e["sequence_number"] for e in replay] == list(range(len(replay)))
    assert replay[-1]["type"] == "response.completed"
    resumed = [json.loads(d) for d in sse_data(c.get(f"/v1/responses/{done['id']}?stream=true&starting_after=4").text)]
    assert resumed[0]["sequence_number"] == 5

    assert c.delete(f"/v1/responses/{done['id']}").json()["deleted"] is True
    assert c.get(f"/v1/responses/{done['id']}").status_code == 404


def test_foreground_results_are_not_stored(env):
    r = env.client.post("/v1/responses", json={"model": "cursor", "input": "quick"}).json()
    assert r["status"] == "completed" and r["conversation"] is None
    row = env.client.app.state.tokenia.store.get_response(r["id"])
    assert row["output_text"] is None and row["usage"]["input_tokens"] == 6


def test_opencode_session_has_its_own_home_and_sandbox(env):
    c = env.client
    session = c.post("/v1/sessions", json={"vendor": "opencode", "name": "oc", "workspace": str(env.workspace),
                                           "scope": [str(env.tmp / "extra")], "instructions": "Use tabs."}).json()
    native = session["backend_session_id"]
    assert session["id"] == f"opencode:{native}" and native.startswith("ses_")
    home = env.config.root / "agents" / session["id"].replace(":", "_")
    first = c.post("/v1/responses", json={"model": "opencode-local", "conversation": "oc", "input": "first",
                                          "chat_template_kwargs": {"enable_thinking": False}}).json()
    assert first["status"] == "completed" and first["output"][0]["content"][0]["text"] == "echo: first"
    assert first["usage"]["input_tokens"] == 10
    # The turn runs on a private server in the sandbox; `opencode run` follows it from outside.
    bwrap, serve, call = env.calls()[-3:]
    assert bwrap["vendor"] == "bwrap" and str(env.tmp / "extra") in bwrap["argv"] and str(home) in bwrap["argv"]
    assert serve["vendor"] == "opencode-serve" and serve["config_home"] == str(home / "config")
    assert bwrap["argv"][bwrap["argv"].index("--") + 2] == "serve"
    assert call["stdin"] == "first" and "--title" in call["argv"] and call["config_home"] == str(home / "config")
    assert "--server" in call["argv"] and call["server_password"] and "--standalone" not in call["argv"]
    settings = json.loads((home / "config/opencode/opencode.json").read_text())
    assert settings["provider"]["tokenia"]["models"]["chat-local"]["options"]["chat_template_kwargs"] == {
        "enable_thinking": False}
    assert (home / "instructions.md").read_text() == "Use tabs.\n"
    assert ["--session", native] == call["argv"][call["argv"].index("--session"):][:2]

    c.patch("/v1/sessions/oc", json={"instructions": None})
    second = c.post("/v1/responses", json={"model": "opencode-local", "conversation": "oc", "input": "second",
                                           "extra_access": "yolo"}).json()
    assert second["status"] == "completed"
    call = env.calls()[-1]
    assert call["vendor"] == "opencode" and ["--session", native] == call["argv"][call["argv"].index("--session"):][:2]
    assert not (home / "instructions.md").exists()
    assert "options" not in json.loads((home / "config/opencode/opencode.json").read_text())[
        "provider"]["tokenia"]["models"]["chat-local"]  # options apply to one request only

    c.delete("/v1/sessions/oc")
    assert not home.exists()


def test_opencode_headless_cleans_up(env):
    r = env.client.post("/v1/chat/completions", json={"model": "opencode-local",
                                                      "messages": [{"role": "user", "content": "hello"}]})
    assert r.status_code == 200, r.text
    assert r.json()["choices"][0]["message"]["content"] == "echo: hello"
    assert not any(env.config.tmp_dir.iterdir())


def test_responses_stream_events(env):
    r = env.client.post("/v1/responses", json={"model": "claude", "input": "streamed", "stream": True})
    events = [json.loads(d) for d in sse_data(r.text)]
    kinds = [e["type"] for e in events]
    assert kinds[0] == "response.created" and kinds[-1] == "response.completed"
    assert "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta") == "echo: streamed"
    assert "event: response.output_text.delta" in r.text


def test_keys_add(tmp_path):
    from tokenia.keys import add

    path = tmp_path / "keys.toml"
    key = add("laptop", path)
    add("phone", path)
    assert path.stat().st_mode & 0o777 == 0o600
    assert load_config(tmp_path / "config.toml").key_name(key) == "laptop"
    with pytest.raises(SystemExit, match="already has a key"):
        add("laptop", path)


CHAT = {"chat": {"url": "http://127.0.0.1:8765/mcp", "headers": {"Authorization": "Bearer chat_secret"}}}


def test_claude_session_mcp_servers(env):
    c = env.client
    created = c.post("/v1/sessions", json={"vendor": "claude", "name": "bot", "workspace": str(env.workspace),
                                           "mcp_servers": CHAT})
    assert created.status_code == 201, created.text
    shown = {"chat": {"url": "http://127.0.0.1:8765/mcp", "headers": {"Authorization": "…"}}}
    assert created.json()["mcp_servers"] == shown
    assert c.get("/v1/sessions/bot").json()["mcp_servers"] == shown
    assert "chat_secret" not in c.get("/v1/sessions").text

    for access, allowed in (("none", ["mcp__chat"]), ("ro", ["Read", "Grep", "Glob", "WebSearch", "WebFetch", "mcp__chat"])):
        r = c.post("/v1/responses", json={"model": "claude", "conversation": "bot", "input": "hi", "extra_access": access})
        assert r.json()["status"] == "completed", r.text
        call = env.calls()[-1]
        argv = call["argv"]
        assert "--strict-mcp-config" in argv and "chat_secret" not in " ".join(argv)
        assert argv[argv.index("--allowedTools") + 1:][:len(allowed)] == allowed
        assert call["mcp_file_mode"] == "0o600"
        assert call["mcp_config"] == {"mcpServers": {"chat": {"type": "http", **CHAT["chat"]}}}
        assert not Path(call["mcp_file"]).exists()  # removed after the turn
    assert not any(env.config.tmp_dir.iterdir())

    # PATCH replaces the set; an empty one removes it.
    assert c.patch("/v1/sessions/bot", json={"mcp_servers": {}}).json()["mcp_servers"] == {}
    c.post("/v1/responses", json={"model": "claude", "conversation": "bot", "input": "hi"})
    assert "--mcp-config" not in env.calls()[-1]["argv"] and "--allowedTools" not in env.calls()[-1]["argv"]
    for log in (env.config.root / "log").glob("*"):
        assert "chat_secret" not in log.read_text()


def test_codex_session_mcp_headers_travel_in_the_environment(env):
    c = env.client
    c.post("/v1/sessions", json={"vendor": "codex", "name": "cx", "workspace": str(env.workspace), "mcp_servers": CHAT})
    for _ in range(2):  # a new thread, then a resumed one
        assert c.post("/v1/responses", json={"model": "codex", "conversation": "cx", "input": "hi"}).json()["status"] == "completed"
        call = env.calls()[-1]
        argv = " ".join(call["argv"])
        assert 'mcp_servers.chat.url="http://127.0.0.1:8765/mcp"' in argv
        assert 'mcp_servers.chat.default_tools_approval_mode="approve"' in argv
        assert 'mcp_servers.chat.env_http_headers={"Authorization" = "TOKENIA_MCP_TOKEN_0_0"}' in argv
        assert "chat_secret" not in argv and call["mcp_env"] == {"TOKENIA_MCP_TOKEN_0_0": "Bearer chat_secret"}
    assert env.calls()[-1]["thread"]["threadId"]  # resumed


def test_opencode_session_mcp_servers(env):
    c = env.client
    session = c.post("/v1/sessions", json={"vendor": "opencode", "name": "oc", "workspace": str(env.workspace),
                                           "mcp_servers": CHAT}).json()
    assert c.post("/v1/responses", json={"model": "opencode-local", "conversation": "oc", "input": "hi"}).json()["status"] == "completed"
    native = session["backend_session_id"]
    assert session["id"] == f"opencode:{native}" and native.startswith("ses_")
    home = env.config.root / "agents" / session["id"].replace(":", "_")
    path = home / "config/opencode/opencode.json"
    assert oct(path.stat().st_mode & 0o777) == "0o600"
    assert json.loads(path.read_text())["mcp"] == {"chat": {"type": "remote", "enabled": True, **CHAT["chat"]}}
    assert "execute tool" in (home / "tokenia.md").read_text()


def test_mcp_servers_refused_where_they_cannot_apply(env):
    c = env.client
    r = c.post("/v1/sessions", json={"vendor": "cursor", "workspace": str(env.workspace), "mcp_servers": CHAT})
    assert r.status_code == 400 and "cursor" in r.json()["error"]["message"]
    r = c.post("/v1/chat/completions", json={"model": "cursor", "mcp_servers": CHAT,
                                             "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 400
    c.post("/v1/sessions", json={"vendor": "claude", "name": "bot", "workspace": str(env.workspace)})
    r = c.post("/v1/responses", json={"model": "claude", "conversation": "bot", "input": "hi", "mcp_servers": CHAT})
    assert r.status_code == 400 and "PATCH" in r.json()["error"]["message"]
    for bad in ({"bad name": CHAT["chat"]}, {"chat": {"url": "file:///etc/passwd"}}):
        assert c.post("/v1/sessions", json={"vendor": "claude", "workspace": str(env.workspace),
                                            "mcp_servers": bad}).status_code in (400, 422)


def test_headless_claude_call_with_mcp_servers(env):
    r = env.client.post("/v1/chat/completions", json={"model": "claude", "mcp_servers": CHAT,
                                                      "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200, r.text
    assert env.calls()[-1]["mcp_config"]["mcpServers"]["chat"]["headers"] == {"Authorization": "Bearer chat_secret"}
    assert not any(env.config.tmp_dir.iterdir())


def test_quota(env, monkeypatch):
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo
    later = (datetime.now(ZoneInfo("America/Los_Angeles")) + timedelta(days=3)).strftime("%b %-d")  # always ahead
    monkeypatch.setenv("FAKE_USAGE", f"Subscription\n\nCurrent week (all models): 40% used · resets {later}, 2pm "
                       f"(America/Los_Angeles)\nCurrent week (Fable): 0% used · resets {later}, 2pm (America/Los_Angeles)\n")
    data = {q["vendor"]: q for q in env.client.get("/v1/quota").json()["data"]}
    assert [w["name"] for w in data["claude"]["windows"]] == ["week", "week_fable"]
    assert data["claude"]["windows"][0]["budget_left_pct"] == 60 and data["claude"]["error"] is None
    five, week = data["codex"]["windows"]
    assert data["codex"]["plan"] == "plus"
    assert five["name"] == "5h" and five["budget_left_pct"] == 70 and five["time_left_pct"] == 50
    assert week["name"] == "week" and week["budget_left_pct"] == 100 and week["resets_at"] is None  # it started over
    assert env.client.get("/v1/quota/cursor").status_code == 404


def test_quota_reports_errors_without_caching_them(env):
    first = env.client.get("/v1/quota/claude").json()  # FAKE_USAGE unset: an API key, no plan windows
    assert first["windows"] == [] and "no plan windows" in first["error"]


def test_instruction_files_are_read_every_turn(env):
    c = env.client
    skill = env.tmp / "SKILL.md"
    skill.write_text("Post in the thread.")
    session = c.post("/v1/sessions", json={"vendor": "claude", "name": "bot", "workspace": str(env.workspace),
                                           "instructions": "Be brief.", "instruction_files": [str(skill)]})
    assert session.status_code == 201, session.text
    assert session.json()["instruction_files"] == [str(skill)]

    def appended():
        return env.calls()[-1]["system_prompt"]

    assert c.post("/v1/responses", json={"model": "claude", "conversation": "bot", "input": "a"}).json()["status"] == "completed"
    assert appended() == "Be brief.\n\nPost in the thread."
    skill.write_text("Post in the thread, then update the task.")
    c.post("/v1/responses", json={"model": "claude", "conversation": "bot", "input": "b"})
    assert appended() == "Be brief.\n\nPost in the thread, then update the task."

    skill.unlink()
    calls = len(env.calls())
    failed = c.post("/v1/responses", json={"model": "claude", "conversation": "bot", "input": "c"}).json()
    assert failed["status"] == "failed" and str(skill) in failed["error"]["message"]
    assert len(env.calls()) == calls  # the CLI never ran

    assert c.patch("/v1/sessions/bot", json={"instruction_files": None}).json()["instruction_files"] == []
    assert c.post("/v1/responses", json={"model": "claude", "conversation": "bot", "input": "d"}).json()["status"] == "completed"
    assert appended() == "Be brief."


def test_codex_hears_when_an_instruction_file_changes(env):
    c = env.client
    skill = env.tmp / "SKILL.md"
    skill.write_text("Rule one.")
    c.post("/v1/sessions", json={"vendor": "codex", "name": "cx", "workspace": str(env.workspace),
                                 "instruction_files": [str(skill)]})
    c.post("/v1/responses", json={"model": "codex", "conversation": "cx", "input": "a"})
    assert env.calls()[-1]["stdin"].startswith("[Instructions]\nRule one.")
    c.post("/v1/responses", json={"model": "codex", "conversation": "cx", "input": "b"})
    assert env.calls()[-1]["stdin"] == "b"  # unchanged: not sent again
    skill.write_text("Rule two.")
    c.post("/v1/responses", json={"model": "codex", "conversation": "cx", "input": "c"})
    assert env.calls()[-1]["stdin"].startswith("[Updated instructions: these replace any earlier ones]\nRule two.")


def test_instruction_files_must_exist_and_be_absolute(env):
    c = env.client
    for bad in (["relative.md"], [str(env.tmp / "missing.md")], [str(env.workspace)]):
        r = c.post("/v1/sessions", json={"vendor": "claude", "workspace": str(env.workspace), "instruction_files": bad})
        assert r.status_code == 400 and r.json()["error"]["param"] == "instruction_files"
    skill = env.tmp / "SKILL.md"
    skill.write_text("x")
    c.post("/v1/sessions", json={"vendor": "claude", "name": "bot", "workspace": str(env.workspace)})
    r = c.post("/v1/responses", json={"model": "claude", "conversation": "bot", "input": "hi",
                                      "instruction_files": [str(skill)]})
    assert r.status_code == 400
    r = c.post("/v1/chat/completions", json={"model": "claude", "instruction_files": [str(skill)],
                                             "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200 and env.calls()[-1]["system_prompt"] == "x"


def test_priority_field(env):
    ok = env.client.post("/v1/chat/completions", json={"model": "claude", "priority": "high",
                                                       "messages": [{"role": "user", "content": "hi"}]})
    assert ok.status_code == 200
    bad = env.client.post("/v1/responses", json={"model": "claude", "input": "hi", "priority": "urgent"})
    assert bad.status_code in (400, 422)


def test_old_response_records_are_deleted(tmp_path):
    from tokenia.store import Store, now

    store = Store(tmp_path / "t.db")
    day = 86400
    for rid, status, age in (("old", "completed", 40), ("new", "completed", 2), ("stuck", "in_progress", 40)):
        store.insert_response({"id": rid, "session_id": None, "model": "claude", "background": True,
                               "status": status, "created_at": now() - age * day})
        if status == "completed":
            store.update_response(rid, completed_at=now() - age * day, output_text="x", expires_at=now() - age * day + day)
    store.purge_expired(30 * day)
    assert store.get_response("old") is None and store.get_response("stuck") is not None
    assert store.get_response("new")["output_text"] is None  # its result had expired: erased, record kept


def test_each_agent_platform_has_its_own_file(tmp_path):
    (tmp_path / "opencode.toml").write_text(
        'instructions = "House rule."\n'
        '[settings.agent.build]\nprompt = "Be a fruit oracle."\n'
        '[models.opencode-local]\nenabled = false\n'
        '[models.opencode-big]\nmodel = "chat-free"\ncontext_tokens = 200000\n')
    (tmp_path / "cursor.toml").write_text('executable = "/opt/agent"\n')
    (tmp_path / "providers").mkdir()
    (tmp_path / "providers" / "lan-chat.toml").write_text('base_url = "http://lan.example/v1"\n[models.chat-local]\nmodel = "chat"\n')
    config = load_config(tmp_path / "config.toml")
    assert config.opencode.instructions == "House rule."
    assert config.opencode.settings == {"agent": {"build": {"prompt": "Be a fruit oracle."}}}
    assert "opencode-local" not in config.models and config.models["opencode-big"].vendor == "opencode"
    assert config.executables["cursor"] == "/opt/agent"

    for name, text, message in (
        ("codex.toml", "[models.claude]\nmodel = 'opus'\n", "set it in claude.toml"),
        ("codex.toml", "sandbox = 'bwrap'\n", "unknown setting sandbox"),
        ("codex.toml", "[models.codex]\nreasoning = 'high'\n", "codex: unknown setting reasoning"),
        ("config.toml", "[vendors.opencode]\nsandbox = ''\n", r"unknown section \[vendors\]"),
        ("opencode.toml", "[models.chat-local]\nmodel = 'chat-free'\ncontext_tokens = 9000\n", "chat-local: both"),
    ):
        (tmp_path / name).write_text(text)
        with pytest.raises(ValueError, match=message):
            load_config(tmp_path / "config.toml")
        (tmp_path / name).unlink()


def test_headless_calls_leave_no_cli_transcripts(env, monkeypatch):
    monkeypatch.setenv("HOME", str(env.tmp))
    c = env.client
    for model in ("claude", "codex", "cursor"):
        assert c.post("/v1/chat/completions", json={"model": model, "messages": [{"role": "user", "content": "hi"}]}).status_code == 200
    claude, codex, cursor = env.calls()[-3:]
    assert "--no-session-persistence" in claude["argv"] and codex["ephemeral"]
    from tokenia.agents.claude_files import forget_project
    projects = env.tmp / ".claude" / "projects"
    (projects / "-a-b" / "memory").mkdir(parents=True)
    (projects / "-a-c" / "memory").mkdir(parents=True)
    (projects / "-a-c" / "s.jsonl").write_text("{}")
    forget_project("/a/b"), forget_project("/a.c")
    assert not (projects / "-a-b").exists() and (projects / "-a-c" / "s.jsonl").exists()
    assert (projects / "-a-c" / "memory").is_dir()  # a folder in use is left whole
    # Claude's notes on a headless call's sub-agents go with it, in a folder of yours too.
    assert c.post("/v1/responses", json={"model": "claude", "input": "SUBAGENT", "workspace": str(env.workspace)}).json()["status"] == "completed"
    assert not (projects / re.sub(r"[^A-Za-z0-9]", "-", str(env.workspace))).exists()
    chats = env.tmp / ".cursor" / "chats"
    assert chats.is_dir() and not any(chats.iterdir())  # the run's chat and its folder are gone
    assert not any((env.tmp / ".cursor" / "projects").iterdir())  # and its copy, with the throwaway folder's

    # Sessions keep their transcripts: the CLI resumes from them.
    for vendor, model in (("claude", "claude"), ("codex", "codex"), ("cursor", "cursor")):
        made = c.post("/v1/sessions", json={"vendor": vendor, "name": f"keep-{vendor}", "workspace": str(env.workspace)})
        assert c.post("/v1/responses", json={"model": model, "conversation": f"keep-{vendor}", "input": "hi"}).json()["status"] == "completed"
    claude, codex, cursor = [call for call in env.calls() if call["stdin"] == "hi"][-3:]
    assert "--no-session-persistence" not in claude["argv"] and not codex["ephemeral"]
    assert list(chats.glob(f"*/{made.json()['backend_session_id']}"))


def test_a_sessions_id_is_its_cli_conversation(env):
    c = env.client
    claude = c.post("/v1/sessions", json={"vendor": "claude", "name": "cl", "workspace": str(env.workspace)}).json()
    native = claude["backend_session_id"]
    assert claude["id"] == f"claude:{native}" and len(native) == 36  # a UUID, chosen before the first turn
    for text in ("one", "two"):
        assert c.post("/v1/responses", json={"model": "claude", "conversation": claude["id"], "input": text}).json()["status"] == "completed"
    first, second = env.calls()[-2:]
    assert ["--session-id", native] == first["argv"][first["argv"].index("--session-id"):][:2]
    assert ["--resume", native] == second["argv"][second["argv"].index("--resume"):][:2]

    cursor = c.post("/v1/sessions", json={"vendor": "cursor", "workspace": str(env.workspace)}).json()
    assert cursor["id"].startswith("cursor:cursor-chat-")  # from `agent create-chat`
    assert c.post("/v1/responses", json={"model": "cursor", "conversation": cursor["id"], "input": "hi"}).json()["status"] == "completed"
    call = env.calls()[-1]
    assert ["--resume", cursor["backend_session_id"]] == call["argv"][call["argv"].index("--resume"):][:2]
    assert c.get(f"/v1/sessions/{cursor['id']}").json()["name"] is None


def test_taking_over_a_conversation_from_the_cli(env):
    c = env.client
    home = env.tmp / "home"
    other = env.tmp / "extra"
    (home / ".claude/projects/-x").mkdir(parents=True)
    (home / ".claude/projects/-x/abc-1.jsonl").write_text(json.dumps({"type": "summary"}) + "\n"
                                                         + json.dumps({"cwd": str(other)}) + "\n")
    made = c.post("/v1/sessions", json={"id": "claude:abc-1", "name": "mine"})
    assert made.status_code == 201, made.text
    assert made.json()["workspace"] == str(other)  # where the conversation ran
    assert c.post("/v1/sessions", json={"id": "claude:abc-1"}).json()["error"]["code"] == "session_exists"
    assert c.post("/v1/sessions", json={"id": "claude:nope"}).status_code == 404
    assert c.post("/v1/sessions", json={"id": "claude:a/b"}).status_code == 400
    assert c.post("/v1/sessions", json={"id": "claude:abc-1", "vendor": "codex"}).status_code == 400
    r = c.post("/v1/responses", json={"model": "claude", "conversation": "mine", "input": "go on"}).json()
    assert r["status"] == "completed"
    call = env.calls()[-1]
    assert ["--resume", "abc-1"] == call["argv"][call["argv"].index("--resume"):][:2] and call["cwd"] == str(other)

    # Only an explicit takeover makes a session: a turn on an unknown id never brings one back.
    (home / ".claude/projects/-x/abc-2.jsonl").write_text(json.dumps({"cwd": str(env.workspace)}) + "\n")
    assert c.post("/v1/responses", json={"model": "claude", "conversation": "claude:abc-2", "input": "hi"}).status_code == 404

    # Codex records the folder in its rollout; Cursor in the chat's meta.json.
    rollouts = env.tmp / "codex-home/sessions/2026/01/01"
    rollouts.mkdir(parents=True)
    (rollouts / "rollout-2026-01-01T00-00-00-th-7.jsonl").write_text(
        json.dumps({"type": "session_meta", "payload": {"id": "th-7", "cwd": str(env.workspace)}}) + "\n")
    assert c.post("/v1/sessions", json={"id": "codex:th-7"}).json()["workspace"] == str(env.workspace)
    (home / ".cursor/chats/0abc/chat-5").mkdir(parents=True)
    (home / ".cursor/chats/0abc/chat-5/meta.json").write_text(json.dumps({"cwd": str(env.workspace)}))
    assert c.post("/v1/sessions", json={"id": "cursor:chat-5"}).json()["workspace"] == str(env.workspace)


def test_taking_over_an_opencode_conversation_copies_it(env):
    c = env.client
    for bad in ("opencode:--help", "cursor:-x", "claude:a/b"):
        assert c.post("/v1/sessions", json={"id": bad, "workspace": str(env.workspace)}).status_code == 400, bad
    assert c.post("/v1/sessions", json={"id": "opencode:ses_mine1"}).json()["error"]["param"] == "workspace"
    assert c.post("/v1/sessions", json={"id": "opencode:ses_other", "workspace": str(env.workspace)}).status_code == 404
    made = c.post("/v1/sessions", json={"id": "opencode:ses_mine1", "workspace": str(env.workspace)})
    assert made.status_code == 201, made.text
    imported = [call for call in env.calls() if call["vendor"] == "opencode-import"][-1]
    assert imported["file"]["info"]["id"] == "ses_mine1"
    assert imported["data_home"] == str(env.config.root / "agents" / "opencode_ses_mine1" / "data")
    assert not (env.config.root / "agents" / "opencode_ses_mine1" / "import.json").exists()


def test_a_session_open_in_a_terminal_waits_for_it(env):
    c = env.client
    session = c.post("/v1/sessions", json={"vendor": "claude", "name": "held", "workspace": str(env.workspace)}).json()
    assert c.post("/v1/sessions/held/hold", json={"pid": os.getpid()}).json()["open_in_terminal"] is True
    busy = c.post("/v1/responses", json={"model": "claude", "conversation": "held", "input": "hi"})
    assert busy.status_code == 409 and busy.json()["error"]["code"] == "session_busy"
    assert c.delete("/v1/sessions/held").status_code == 409
    c.delete("/v1/sessions/held/hold")
    assert c.post("/v1/responses", json={"model": "claude", "conversation": "held", "input": "hi"}).json()["status"] == "completed"

    gone = subprocess.Popen(["true"])
    gone.wait()
    c.post(f"/v1/sessions/{session['id']}/hold", json={"pid": gone.pid})  # its process has ended: no hold
    assert c.post("/v1/responses", json={"model": "claude", "conversation": "held", "input": "hi"}).json()["status"] == "completed"


def test_json_sent_as_a_form_like_curl_d(env):
    r = env.client.post("/v1/sessions", content=json.dumps({"vendor": "claude", "workspace": str(env.workspace)}),
                        headers={"Content-Type": "application/x-www-form-urlencoded"})
    assert r.status_code == 201, r.text


def test_deleting_a_session_deletes_its_conversation(env):
    c = env.client
    home = env.tmp / "home"
    made = {}
    for vendor, model in (("claude", "claude"), ("codex", "codex"), ("cursor", "cursor")):
        made[vendor] = c.post("/v1/sessions", json={"vendor": vendor, "workspace": str(env.workspace)}).json()
        assert c.post("/v1/responses", json={"model": model, "conversation": made[vendor]["id"], "input": "hi"}).json()["status"] == "completed"
    claude = made["claude"]["backend_session_id"]
    project = next((home / ".claude/projects").iterdir())
    (project / claude / "subagents").mkdir(parents=True)  # what Claude keeps beside a transcript
    (project / "mine.jsonl").write_text("{}")  # someone else's conversation in the same folder
    for name in ("file-history", "session-env"):
        (home / ".claude" / name / claude).mkdir(parents=True)
    cursor = made["cursor"]["backend_session_id"]
    assert list(home.glob(f".cursor/chats/*/{cursor}")) and list(home.glob(f".cursor/projects/*/agent-transcripts/{cursor}"))

    for vendor in made:
        assert c.delete(f"/v1/sessions/{made[vendor]['id']}").status_code == 200
    assert not list(home.glob(f".claude/**/{claude}*")) and (project / "mine.jsonl").exists()
    assert [call["argv"] for call in env.calls() if call["vendor"] == "codex-delete"] == [
        ["delete", "--force", made["codex"]["backend_session_id"]]]
    assert not list((env.tmp / "codex-home/sessions").rglob(f"*{made['codex']['backend_session_id']}*"))
    assert not list(home.glob(f".cursor/**/{cursor}"))
    assert list(home.glob(".cursor/projects/*/.workspace-trusted"))  # the workspace's own Cursor folder stays

    # If the CLI can't delete it, the session stays, so deleting can be tried again.
    stuck = c.post("/v1/sessions", json={"vendor": "codex", "workspace": str(env.workspace)}).json()
    native = stuck["backend_session_id"]
    store = c.app.state.tokenia.store
    store.update_session(stuck["id"], backend_session_id="stuck-1")
    rollouts = next((env.tmp / "codex-home/sessions").rglob(f"*{native}.jsonl"))
    rollouts.rename(rollouts.with_name(rollouts.name.replace(native, "stuck-1")))
    failed = c.delete(f"/v1/sessions/{stuck['id']}")
    assert failed.status_code == 502 and c.get(f"/v1/sessions/{stuck['id']}").status_code == 200


def test_deleting_a_shared_session_leaves_the_conversation(env):
    c = env.client
    home = env.tmp / "home"
    (home / ".claude/projects/-x").mkdir(parents=True)
    transcript = home / ".claude/projects/-x/theirs-1.jsonl"
    transcript.write_text(json.dumps({"cwd": str(env.workspace)}) + "\n")
    shared = c.post("/v1/sessions", json={"id": "claude:theirs-1"}).json()
    assert shared["shared"] is True
    assert c.post("/v1/responses", json={"model": "claude", "conversation": shared["id"], "input": "hi"}).json()["status"] == "completed"
    assert c.delete(f"/v1/sessions/{shared['id']}").json()["deleted"] is True
    assert transcript.exists() and c.get(f"/v1/sessions/{shared['id']}").status_code == 404
    assert c.post("/v1/sessions", json={"id": "claude:theirs-1"}).status_code == 201  # it can be taken over again

    own = c.post("/v1/sessions", json={"vendor": "claude", "workspace": str(env.workspace)}).json()
    assert own["shared"] is False

    oc = c.post("/v1/sessions", json={"id": "opencode:ses_mine2", "workspace": str(env.workspace)}).json()
    copy = env.config.root / "agents" / "opencode_ses_mine2"
    assert oc["shared"] is True and copy.is_dir()
    c.delete(f"/v1/sessions/{oc['id']}")
    assert not copy.exists()  # Tokenia's copy goes; the original in your OpenCode is never touched


def test_a_session_open_in_a_cli_window_holds_its_turns(env, monkeypatch):
    import fcntl

    import tokenia.agents.claude_files as claude_module

    c = env.client
    runs = c.app.state.tokenia.runs
    heard: asyncio.Queue = asyncio.Queue()
    runs.listeners.add(heard)

    def events():  # the terminal ones (turns are announced too)
        runs.watch()
        out = []
        while not heard.empty():
            out.append(heard.get_nowait())
        return [e for e in out if not e["type"].startswith("session.turn.")]

    # Codex: its background service locks the conversation (flock) while a window has it loaded.
    codex = c.post("/v1/sessions", json={"vendor": "codex", "workspace": str(env.workspace)}).json()
    lock = env.tmp / "codex-home" / "thread-writer-locks" / f"{codex['backend_session_id']}.lock"
    lock.parent.mkdir()
    window = open(lock, "w")
    fcntl.flock(window, fcntl.LOCK_EX)
    me = os.getpid()
    assert events() == [{"type": "session.opened", "session": codex["id"], "terminal": {"cli": "codex", "pid": me}}]
    got = c.get(f"/v1/sessions/{codex['id']}").json()
    assert got["open_in_terminal"] is True and got["terminal"] == {"cli": "codex", "pid": me}
    refused = c.post("/v1/responses", json={"model": "codex", "conversation": codex["id"], "input": "hi"})
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "session_busy"
    assert events() == []  # no change, no event
    window.close()  # the window closed (and Codex let the conversation go)
    assert events() == [{"type": "session.released", "session": codex["id"]}]
    assert c.post("/v1/responses", json={"model": "codex", "conversation": codex["id"], "input": "hi"}).json()["status"] == "completed"

    # If a window opens just after the check, Codex refuses the turn itself: still a 409.
    late = c.post("/v1/responses", json={"model": "codex", "conversation": codex["id"], "input": "WRITER"})
    assert late.status_code == 409 and late.json()["error"]["code"] == "session_busy"
    background = c.post("/v1/responses", json={"model": "codex", "conversation": codex["id"], "input": "WRITER",
                                                "background": True}).json()
    for _ in range(100):
        background = c.get(f"/v1/responses/{background['id']}").json()
        if background["status"] not in ("queued", "in_progress"):
            break
        time.sleep(0.05)
    assert background["status"] == "failed" and "open in a terminal" in background["error"]["message"]

    # Cursor: a running Cursor keeps the chat's database open, locked as SQLite does (POSIX locks).
    cursor = c.post("/v1/sessions", json={"vendor": "cursor", "workspace": str(env.workspace)}).json()
    assert c.post("/v1/responses", json={"model": "cursor", "conversation": cursor["id"], "input": "hi"}).json()["status"] == "completed"
    store = next((env.tmp / "home" / ".cursor" / "chats").glob(f"*/{cursor['backend_session_id']}")) / "store.db"
    db = open(store, "w")
    fcntl.lockf(db, fcntl.LOCK_EX)
    assert events() == [{"type": "session.opened", "session": cursor["id"], "terminal": {"cli": "cursor", "pid": me}}]
    db.close()
    assert events() == [{"type": "session.released", "session": cursor["id"]}]

    # Claude: its record of running CLIs, for a terminal window ("cli"), not `claude -p` ("sdk-cli").
    claude = c.post("/v1/sessions", json={"vendor": "claude", "workspace": str(env.workspace)}).json()
    records = env.tmp / "home" / ".claude" / "sessions"
    records.mkdir(parents=True)
    record = {"pid": me, "sessionId": claude["backend_session_id"], "entrypoint": "sdk-cli", "kind": "interactive"}
    (records / f"{me}.json").write_text(json.dumps(record))
    monkeypatch.setattr(claude_module, "process_command", lambda pid: "claude --resume")
    assert events() == []
    (records / f"{me}.json").write_text(json.dumps({**record, "entrypoint": "cli"}))
    assert events() == [{"type": "session.opened", "session": claude["id"], "terminal": {"cli": "claude", "pid": me}}]
    monkeypatch.setattr(claude_module, "process_command", lambda pid: "")  # the record of a CLI that crashed
    assert events() == [{"type": "session.released", "session": claude["id"]}]

    # Open by hand: tokenia open won't open a second window, and the session can't be deleted.
    (records / f"{me}.json").write_text(json.dumps({**record, "entrypoint": "cli"}))
    monkeypatch.setattr(claude_module, "process_command", lambda pid: "claude --resume")
    assert events()[0]["type"] == "session.opened"
    assert c.post(f"/v1/sessions/{claude['id']}/hold", json={"pid": me + 1}).status_code == 409
    assert c.delete(f"/v1/sessions/{claude['id']}").status_code == 409
    assert c.get("/v1/sessions").json()["data"][-1]["terminal"] == {"cli": "claude", "pid": me}
    (records / f"{me}.json").unlink()
    assert events() == [{"type": "session.released", "session": claude["id"]}]

    # tokenia open: its hold, told at once.
    c.post(f"/v1/sessions/{claude['id']}/hold", json={"pid": me})
    assert heard.get_nowait()["terminal"] == {"cli": "tokenia open", "pid": me}
    c.delete(f"/v1/sessions/{claude['id']}/hold")
    assert heard.get_nowait() == {"type": "session.released", "session": claude["id"]}
    runs.listeners.discard(heard)


def test_reading_held_locks():
    from tokenia.agents.base import read_locks

    text = ("1: FLOCK  ADVISORY  WRITE 605475 103:02:16908001 0 EOF\n"
            "1: -> FLOCK  ADVISORY  WRITE 777 103:02:16908001 0 EOF\n"
            "29: POSIX  ADVISORY  READ 3623579 103:02:16908375 128 128\n"
            "garbage\n")
    assert read_locks(text) == {("103:02", 16908001): 605475, ("103:02", 16908375): 3623579}


def test_no_session_is_named_events(env):
    r = env.client.post("/v1/sessions", json={"vendor": "claude", "workspace": str(env.workspace), "name": "events"})
    assert r.status_code == 400


def test_a_sessions_history_and_where_an_import_left_off(env):
    c = env.client
    home = env.tmp / "home"
    project = home / ".claude/projects/-ws"
    project.mkdir(parents=True)
    (project / "theirs-9.jsonl").write_text("".join(json.dumps(e) + "\n" for e in [
        {"type": "user", "cwd": str(env.workspace), "timestamp": "2026-12-14T06:00:00Z", "message": {"role": "user", "content": "first"}},
        {"type": "assistant", "message": {"id": "a", "content": [{"type": "text", "text": "one"}]}},
        {"type": "user", "timestamp": "2026-12-14T06:01:00Z", "message": {"role": "user", "content": "second"}},
        {"type": "assistant", "message": {"id": "b", "content": [{"type": "text", "text": "two"}]}},
    ]))
    made = c.post("/v1/sessions", json={"id": "claude:theirs-9"}).json()
    assert made["last_exchange"] == {"user": "second", "assistant": "two", "at": 1797228060}
    history = c.get(f"/v1/sessions/{made['id']}/history", params={"limit": 5}).json()
    assert [e["user"] for e in history["data"]] == ["first", "second"] and history["session"] == made["id"]
    assert c.get(f"/v1/sessions/{made['id']}/history").json()["data"][0]["user"] == "second"  # the last one by default
    assert c.get(f"/v1/sessions/{made['id']}/history", params={"limit": 0}).status_code == 400

    own = c.post("/v1/sessions", json={"vendor": "claude", "workspace": str(env.workspace)}).json()
    assert "last_exchange" not in own  # a new conversation has none
    assert c.get(f"/v1/sessions/{own['id']}/history").json()["data"] == []


def test_activity_in_the_stream_and_what_is_left_running(env):
    c = env.client
    session = c.post("/v1/sessions", json={"vendor": "claude", "workspace": str(env.workspace)}).json()
    with c.stream("POST", "/v1/responses", json={"model": "claude", "conversation": session["id"],
                                                 "input": "ACTIVITY", "stream": True}) as r:
        events = [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]
    items = [(e["type"], e["output_index"], e["item"]["kind"], e["item"]["status"], e["item"]["summary"])
             for e in events if e["type"].startswith("response.output_item") and e["item"]["type"] == "agent_activity"]
    assert items == [
        ("response.output_item.added", 1, "command", "in_progress", "pytest -q"),
        ("response.output_item.done", 1, "command", "completed", "pytest -q"),
        ("response.output_item.added", 2, "command", "in_progress", "make serve"),
    ]
    assert "SECRET OUTPUT" not in json.dumps(events)  # summaries only, never a tool's output
    final = events[-1]["response"]
    assert final["still_running"] == [{"kind": "command", "summary": "make serve"}]
    # Two replies: a message item each, streamed in turn, with the steps between them at their own
    # indexes; the stream's final output lists every streamed item at its index.
    first, second = f"msg_{final['id'][5:]}", f"msg_{final['id'][5:]}_2"
    assert [o.get("id") for o in final["output"]] == [first, "act_t1", "act_t2", second]
    assert final["output"][0]["content"][0]["text"] == "Started it."
    texts = {(e["item_id"], e["output_index"]) for e in events if e["type"] == "response.output_text.delta"}
    assert texts == {(first, 0), (second, 3)}
    done = [(e["output_index"], e["item"]["id"]) for e in events
            if e["type"] == "response.output_item.done" and e["item"]["type"] == "message"]
    assert done == [(0, first), (3, second)]
    got = c.get(f"/v1/responses/{final['id']}").json()
    assert got["still_running"] == final["still_running"] and len(got["output"]) == 2
    assert all(o["type"] == "message" for o in got["output"])  # activity is live only


def test_a_permission_tool_and_mcp_timeouts(env):
    c = env.client
    servers = {"chat": {"url": "http://127.0.0.1:8765/mcp", "headers": {"Authorization": "Bearer x"}, "timeout": 900},
               "kb": {"url": "http://127.0.0.1:8766/mcp", "timeout": 60}}
    tool = {"server": "chat", "tool": "approve"}
    made = c.post("/v1/sessions", json={"vendor": "claude", "workspace": str(env.workspace),
                                        "mcp_servers": servers, "permission_tool": tool})
    assert made.status_code == 201, made.text
    session = made.json()
    assert session["permission_tool"] == tool and session["mcp_servers"]["chat"]["timeout"] == 900
    for access in ("none", "yolo"):  # yolo too: Claude's questions still go to the tool
        c.post("/v1/responses", json={"model": "claude", "conversation": session["id"], "input": "hi",
                                      "extra_access": access})
        call = env.calls()[-1]
        assert call["argv"][call["argv"].index("--permission-prompt-tool") + 1] == "mcp__chat__approve"
        assert call["mcp_timeout"] == "900000"  # one setting for all servers: the longest, in ms

    # Its server must be one of the session's, and stay one.
    bad = c.post("/v1/sessions", json={"vendor": "claude", "workspace": str(env.workspace),
                                       "permission_tool": {"server": "nope", "tool": "x"}})
    assert bad.status_code == 400 and bad.json()["error"]["param"] == "permission_tool"
    dropped = c.patch(f"/v1/sessions/{session['id']}", json={"mcp_servers": {"kb": servers["kb"]}})
    assert dropped.status_code == 400
    cleared = c.patch(f"/v1/sessions/{session['id']}", json={"permission_tool": None}).json()
    assert cleared["permission_tool"] is None
    c.post("/v1/responses", json={"model": "claude", "conversation": session["id"], "input": "hi"})
    assert "--permission-prompt-tool" not in env.calls()[-1]["argv"]
    again = c.patch(f"/v1/sessions/{session['id']}", json={"permission_tool": tool}).json()
    assert again["permission_tool"] == tool

    # Codex can't ask a tool in exec mode; it does take the timeout.
    no = c.post("/v1/sessions", json={"vendor": "codex", "workspace": str(env.workspace),
                                      "mcp_servers": servers, "permission_tool": tool})
    assert no.status_code == 400 and no.json()["error"]["param"] == "permission_tool"
    codex = c.post("/v1/sessions", json={"vendor": "codex", "workspace": str(env.workspace), "mcp_servers": servers}).json()
    c.post("/v1/responses", json={"model": "codex", "conversation": codex["id"], "input": "hi"})
    argv = env.calls()[-1]["argv"]
    assert "mcp_servers.chat.tool_timeout_sec=900" in argv and "mcp_servers.kb.tool_timeout_sec=60" in argv


def test_a_usage_limit_and_an_interrupted_turn(env, monkeypatch):
    c = env.client
    claude = c.post("/v1/sessions", json={"vendor": "claude", "workspace": str(env.workspace)}).json()
    r = c.post("/v1/responses", json={"model": "claude", "conversation": claude["id"], "input": "LIMITED"}).json()
    assert r["status"] == "failed"
    assert {k: r["error"][k] for k in ("code", "vendor", "window", "resets_at")} == {
        "code": "usage_limited", "vendor": "claude", "window": "5h", "resets_at": 1797300000}

    # Codex says it in words only: the window and its reset come from Codex's own quota.
    monkeypatch.setenv("FAKE_CODEX_USED", "100")
    codex = c.post("/v1/sessions", json={"vendor": "codex", "workspace": str(env.workspace)}).json()
    r = c.post("/v1/responses", json={"model": "codex", "conversation": codex["id"], "input": "LIMITED",
                                      "background": True}).json()
    for _ in range(100):
        r = c.get(f"/v1/responses/{r['id']}").json()
        if r["status"] not in ("queued", "in_progress"):
            break
        time.sleep(0.05)
    error = r["error"]
    assert error["code"] == "usage_limited" and error["vendor"] == "codex" and error["window"] == "5h"
    assert error["resets_at"] > time.time()
    chat = c.post("/v1/chat/completions", json={"model": "codex", "messages": [{"role": "user", "content": "LIMITED"}]})
    assert chat.status_code == 429 and chat.json()["error"]["code"] == "usage_limited"

    # Tokenia stopping mid-turn: the turn ends as interrupted.
    store = c.app.state.tokenia.store
    store.insert_response({"id": "resp_cut", "session_id": claude["id"], "model": "claude", "background": False,
                           "status": "in_progress", "created_at": int(time.time())})
    store.mark_interrupted()
    got = c.get("/v1/responses/resp_cut").json()
    assert got["status"] == "failed" and got["error"]["code"] == "interrupted"


def test_context_fill_and_compacting_a_session(env):
    c = env.client
    models = {m["id"]: m for m in c.get("/v1/models").json()["data"]}
    assert models["claude"]["compact"] and models["codex"]["compact"] and models["opencode-local"]["compact"]
    assert models["cursor"]["compact"] is False
    assert models["cursor"]["input"] is False and models["claude"]["input"] and models["codex"]["input"]
    assert all(models[m]["activity"] and models[m]["history"] for m in ("claude", "codex", "cursor", "opencode-local"))

    # Claude: the main agent's last call (a sub-agent's doesn't count), in its model's window.
    session = c.post("/v1/sessions", json={"vendor": "claude", "name": "cl", "workspace": str(env.workspace),
                                          "instructions": "Be brief."}).json()
    assert "context" not in session  # no turn yet: unknown
    turn = c.post("/v1/responses", json={"model": "claude", "conversation": "cl", "input": "hi"}).json()
    assert turn["usage"]["context_tokens"] == 20 and turn["usage"]["context_window"] == 200000
    assert c.get("/v1/sessions/cl").json()["context"]["used_tokens"] == 20

    compacted = c.post("/v1/sessions/cl/compact", json={"instructions": "keep the plan"})
    assert compacted.status_code == 200, compacted.text
    body = compacted.json()
    assert body["status"] == "completed" and body["model"] == "claude"  # the session's last model
    assert env.calls()[-1]["stdin"] == "/compact keep the plan"
    # Its new size, in the window the session's last turn on the same model showed.
    assert body["usage"]["context_tokens"] == 7 and body["usage"]["context_window"] == 200000
    context = c.get("/v1/sessions/cl").json()["context"]
    assert context["used_tokens"] == 7 and context["window"] == 200000 and context["model"] == "claude"

    # Codex: read from its rollout after the turn; compacted through its app server, on the model asked.
    c.post("/v1/sessions", json={"vendor": "codex", "name": "cx", "workspace": str(env.workspace), "instructions": "Use tabs."})
    turn = c.post("/v1/responses", json={"model": "codex", "conversation": "cx", "input": "one"}).json()
    assert turn["usage"]["context_tokens"] == 11 and turn["usage"]["context_window"] == 258400
    assert c.post("/v1/sessions/cx/compact", json={"instructions": "x"}).status_code == 400  # Claude only
    body = c.post("/v1/sessions/cx/compact", json={"model": "codex-flash"}).json()
    assert body["status"] == "completed", body
    resume = [call for call in env.calls() if call["vendor"] == "codex-app-server"][-1]
    assert resume["resume"]["model"] == "gpt-6-luna" and resume["cwd"] == str(env.workspace)
    assert body["usage"]["context_tokens"] == 900 and body["usage"]["context_window"] == 258400
    # The summary may have dropped the instructions sent in a message: the next turn sends them again.
    c.post("/v1/responses", json={"model": "codex", "conversation": "cx", "input": "two"})
    assert env.calls()[-1]["stdin"] == "[Instructions]\nUse tabs.\n\n[Request]\ntwo"

    # OpenCode: each step's tokens, in the model table's window.
    c.post("/v1/sessions", json={"vendor": "opencode", "name": "oc", "workspace": str(env.workspace)})
    turn = c.post("/v1/responses", json={"model": "opencode-local", "conversation": "oc", "input": "x"}).json()
    assert turn["usage"]["context_tokens"] == 12 and turn["usage"]["context_window"] == 65536

    # Cursor can't compact on request.
    c.post("/v1/sessions", json={"vendor": "cursor", "name": "cu", "workspace": str(env.workspace)})
    refused = c.post("/v1/sessions/cu/compact", json={})
    assert refused.status_code == 501 and refused.json()["error"]["code"] == "compact_unsupported"
    assert c.post("/v1/sessions/cl/compact", json={"model": "codex"}).status_code == 400  # another CLI's model


def test_compacting_a_session_open_in_a_codex_window_is_refused(env):
    c = env.client
    c.post("/v1/sessions", json={"vendor": "codex", "name": "cx", "workspace": str(env.workspace)})
    native = c.get("/v1/sessions/cx").json()["backend_session_id"]
    rollout = next((env.tmp / "codex-home" / "sessions").rglob(f"*{native}.jsonl"))
    # A thread Codex refuses to resume for writing (as when a window has it): 409, as for a turn.
    writer = rollout.with_name(rollout.name.replace(native, native + "-writer"))
    writer.write_text(rollout.read_text())
    session = c.post("/v1/sessions", json={"id": f"codex:{native}-writer", "name": "w", "workspace": str(env.workspace)})
    assert session.status_code == 201, session.text
    refused = c.post("/v1/sessions/w/compact", json={})
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "session_busy"


def wait_running(client, response_id, seconds=10):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if client.get(f"/v1/responses/{response_id}").json()["status"] == "in_progress":
            return
        time.sleep(0.05)
    raise AssertionError(f"{response_id} did not start")


@pytest.mark.parametrize("model", ["claude", "opencode-local", "codex"])
def test_a_message_into_a_running_turn(env, model):
    c = env.client
    vendor = model.split("-")[0]
    c.post("/v1/sessions", json={"vendor": vendor, "name": "s", "workspace": str(env.workspace)})
    turn = c.post("/v1/responses", json={"model": model, "conversation": "s", "input": "STEER", "background": True}).json()
    wait_running(c, turn["id"])
    sent = c.post(f"/v1/responses/{turn['id']}/input", json={"input": "use the other branch"})
    assert sent.status_code == 200, sent.text
    assert sent.json()["object"] == "response.input"
    done = wait_done(c, turn["id"])
    assert done["status"] == "completed" and done["output"][-1]["content"][0]["text"] == "steered: use the other branch"
    if vendor == "opencode":
        steer = next(call for call in env.calls() if call["vendor"] == "opencode-steer")
        assert steer["body"] == {"text": "use the other branch", "delivery": "steer"}
    # Once it has ended, a message makes a new turn.
    late = c.post(f"/v1/responses/{turn['id']}/input", json={"input": "and then?"})
    assert late.status_code == 409 and late.json()["error"]["code"] == "turn_ended"


def test_a_message_waits_for_a_queued_turn(env):
    c = env.client
    c.post("/v1/sessions", json={"vendor": "claude", "name": "s", "workspace": str(env.workspace)})
    turn = c.post("/v1/responses", json={"model": "claude", "conversation": "s", "input": "STEER", "background": True}).json()
    # Sent at once, before the CLI is up: it waits, then goes in.
    assert c.post(f"/v1/responses/{turn['id']}/input", json={"input": "early word"}).status_code == 200
    assert wait_done(c, turn["id"])["output"][-1]["content"][0]["text"] == "steered: early word"


def test_messages_mid_turn_need_a_cli_that_takes_them(env):
    c = env.client
    c.post("/v1/sessions", json={"vendor": "cursor", "name": "cu", "workspace": str(env.workspace)})
    turn = c.post("/v1/responses", json={"model": "cursor", "conversation": "cu", "input": "SLEEP", "background": True}).json()
    refused = c.post(f"/v1/responses/{turn['id']}/input", json={"input": "x"})
    assert refused.status_code == 501 and refused.json()["error"]["code"] == "input_unsupported"
    c.post(f"/v1/responses/{turn['id']}/cancel")
    assert c.post("/v1/responses/resp_nothing/input", json={"input": "x"}).status_code == 404
    assert c.post(f"/v1/responses/{turn['id']}/input", json={"input": ""}).status_code == 400


def test_a_message_held_for_a_turn_that_never_started_is_reported(env):
    c = env.client
    c.post("/v1/sessions", json={"vendor": "codex", "name": "cx", "workspace": str(env.workspace)})
    turn = c.post("/v1/responses", json={"model": "codex", "conversation": "cx", "input": "WRITER", "background": True}).json()
    sent = c.post(f"/v1/responses/{turn['id']}/input", json={"input": "also this"})
    if sent.status_code == 200:  # held: the turn then failed before Codex was up, so it never went in
        done = wait_done(c, turn["id"])
        assert done["status"] == "failed" and done["undelivered_input"] == 1
    else:
        assert sent.status_code == 409  # the turn had already ended


def test_cancelling_an_opencode_turn_stops_it_at_once(env):
    c = env.client
    c.post("/v1/sessions", json={"vendor": "opencode", "name": "oc", "workspace": str(env.workspace)})
    turn = c.post("/v1/responses", json={"model": "opencode-local", "conversation": "oc", "input": "SLEEP",
                                         "background": True}).json()
    wait_running(c, turn["id"])
    started = time.monotonic()
    c.post(f"/v1/responses/{turn['id']}/cancel")
    assert wait_done(c, turn["id"])["status"] == "cancelled" and time.monotonic() - started < 15


def test_the_config_template_shows_the_real_defaults(tmp_path):
    """Every commented setting in tokenia/defaults/config.toml, uncommented, is accepted and
    changes nothing: the template shows the built-in defaults, all of them."""
    template = Path(__file__).parent.parent / "tokenia" / "defaults" / "config.toml"
    lines = []
    for line in template.read_text().splitlines():
        if re.match(r"# [a-z_]+ = ", line) and "<repo>" not in line:
            lines.append(line[2:])
        elif line.startswith("["):
            lines.append(line)
    (tmp_path / "config.toml").write_text("\n".join(lines) + "\n")
    shown, default = load_config(tmp_path / "config.toml"), load_config(tmp_path / "none.toml")
    assert shown == default
    import tokenia.config as config_module
    documented = {(section, key) for section, keys in config_module.KNOWN.items() for key in keys}
    found, section = set(), None
    for line in template.read_text().splitlines():
        if line.startswith("["):
            section = line.strip("[]")
        elif m := re.match(r"# ([a-z_]+) = ", line):
            found.add((section, m[1]))
    assert found == documented  # every setting is in the template
    (tmp_path / "typo.toml").write_text("[agents]\nmax_concurent = 3\n")
    with pytest.raises(ValueError, match="agents.max_concurent"):
        load_config(tmp_path / "typo.toml")


def test_the_platform_templates_show_the_real_defaults(tmp_path):
    """claude.toml, codex.toml and cursor.toml, uncommented, change nothing; every [internals]
    switch is in them, and a switch set to false turns that feature off."""
    import tokenia.config as config_module
    for vendor in ("claude", "codex", "cursor"):
        template = Path(__file__).parent.parent / "tokenia" / "defaults" / f"{vendor}.toml"
        lines = [line[2:] for line in template.read_text().splitlines()
                 if re.match(r"# ([a-z_]+ = |\[)", line) and not line.startswith("# enabled")]
        (tmp_path / f"{vendor}.toml").write_text("\n".join(lines) + "\n")
        switches = [m[1] for line in lines if (m := re.match(r"([a-z]+) = true", line))]
        assert tuple(switches) == config_module.INTERNALS[vendor]
    assert load_config(tmp_path / "config.toml") == load_config(tmp_path / "elsewhere" / "config.toml")

    (tmp_path / "codex.toml").write_text("[internals]\nhistory = false\ncontext = true\n")
    assert load_config(tmp_path / "config.toml").internals_off["codex"] == {"history"}
    (tmp_path / "codex.toml").write_text("[internals]\nerase = false\n")  # Codex deletes with its own command
    with pytest.raises(ValueError, match="internals.erase"):
        load_config(tmp_path / "config.toml")
    (tmp_path / "codex.toml").write_text("[internals]\nhistory = \"no\"\n")
    with pytest.raises(ValueError, match="true or false"):
        load_config(tmp_path / "config.toml")


def test_features_on_private_files_can_be_switched_off(env, monkeypatch):
    from tokenia.agents import VENDORS
    c = env.client
    home = env.tmp / "home"
    project = home / ".claude/projects/-ws"
    project.mkdir(parents=True)
    (project / "theirs-1.jsonl").write_text(json.dumps(
        {"type": "user", "cwd": str(env.workspace), "message": {"role": "user", "content": "hi"}}) + "\n")
    own = c.post("/v1/sessions", json={"vendor": "claude", "workspace": str(env.workspace)}).json()
    assert c.post("/v1/responses", json={"model": "claude", "conversation": own["id"], "input": "hi"}).json()["status"] == "completed"
    native = own["backend_session_id"]
    monkeypatch.setattr(VENDORS["claude"], "window", lambda native, seen: os.getpid())
    assert c.get(f"/v1/sessions/{own['id']}").json()["terminal"] is not None

    monkeypatch.setattr(VENDORS["claude"], "switched_off", frozenset({"history", "terminal", "erase", "import"}))
    refused = c.get(f"/v1/sessions/{own['id']}/history")
    assert refused.status_code == 501 and refused.json()["error"]["code"] == "history_unavailable"
    assert c.get(f"/v1/sessions/{own['id']}").json()["terminal"] is None  # never noticed
    refused = c.post("/v1/sessions", json={"id": "claude:theirs-1"})
    assert refused.status_code == 501 and refused.json()["error"]["code"] == "import_unavailable"
    assert c.delete(f"/v1/sessions/{own['id']}").status_code == 200
    assert list(home.glob(f".claude/projects/*/{native}.jsonl"))  # the conversation is kept
    calls = len(env.calls())
    assert c.post("/v1/chat/completions", json={"model": "claude", "messages": [{"role": "user", "content": "hi"}]}).status_code == 200
    assert len(env.calls()) == calls + 1  # a headless call still runs


def test_turns_on_a_session_are_announced_with_their_origin(env):
    c = env.client
    runs = c.app.state.tokenia.runs
    heard: asyncio.Queue = asyncio.Queue()
    runs.listeners.add(heard)
    session = c.post("/v1/sessions", json={"vendor": "claude", "name": "tg", "workspace": str(env.workspace)}).json()
    r = c.post("/v1/responses", json={"model": "claude", "conversation": "tg", "input": "hi", "origin": "telegram:alice"})
    assert r.json()["status"] == "completed" and r.json()["origin"] == "telegram:alice"
    plain = c.post("/v1/responses", json={"model": "claude", "conversation": "tg", "input": "hi"}).json()
    assert "origin" not in plain
    c.post("/v1/chat/completions", json={"model": "claude", "messages": [{"role": "user", "content": "hi"}]})  # no session
    events = []
    while not heard.empty():
        events.append(heard.get_nowait())
    runs.listeners.discard(heard)
    assert events == [
        {"type": "session.turn.started", "session": session["id"], "response": r.json()["id"], "origin": "telegram:alice"},
        {"type": "session.turn.ended", "session": session["id"], "response": r.json()["id"], "origin": "telegram:alice",
         "status": "completed"},
        {"type": "session.turn.started", "session": session["id"], "response": plain["id"], "origin": None},
        {"type": "session.turn.ended", "session": session["id"], "response": plain["id"], "origin": None,
         "status": "completed"},
    ]
    bad = c.post("/v1/responses", json={"model": "claude", "conversation": "tg", "input": "hi", "origin": "a\nb"})
    assert bad.status_code == 400 and bad.json()["error"]["param"] == "origin"


def test_a_compaction_carries_its_origin(env):
    c = env.client
    runs = c.app.state.tokenia.runs
    heard: asyncio.Queue = asyncio.Queue()
    runs.listeners.add(heard)
    c.post("/v1/sessions", json={"vendor": "claude", "name": "cp", "workspace": str(env.workspace)})
    c.post("/v1/responses", json={"model": "claude", "conversation": "cp", "input": "hi"})
    r = c.post("/v1/sessions/cp/compact", json={"origin": "chat:abc"})
    assert r.json()["origin"] == "chat:abc"
    events = []
    while not heard.empty():
        events.append(heard.get_nowait())
    runs.listeners.discard(heard)
    assert [e["origin"] for e in events if e["response"] == r.json()["id"]] == ["chat:abc", "chat:abc"]


def test_web_pages_of_other_sites_are_refused(env):
    c = env.client
    body = json.dumps({"model": "claude", "input": "hi", "extra_access": "yolo", "workspace": str(env.workspace)})
    for headers in ({"Origin": "https://evil.example", "Content-Type": "application/x-www-form-urlencoded"},
                    {"Origin": "http://localhost:8080"},  # another port on this machine is another site
                    {"Sec-Fetch-Site": "cross-site", "Content-Type": "text/plain"},
                    {"Host": "evil.example:65535"}):  # a page's domain pointed at 127.0.0.1 (DNS rebinding)
        r = c.post("/v1/responses", content=body, headers=headers)
        assert r.status_code == 403, (headers, r.text)
    assert c.post("/mcp/search", json={}, headers={"Origin": "https://evil.example"}).status_code == 403
    # The manual's own page, and tools that send no Origin, still work.
    assert c.get("/health", headers={"Origin": "http://testserver", "Sec-Fetch-Site": "same-origin"}).status_code == 200
    for host in ("127.0.0.1:65535", "[::1]:65535", "localhost", "100.101.1.2:65535"):
        assert c.get("/health", headers={"Host": host}).status_code == 200, host
    named = replace(env.config, hostnames=frozenset({"box.tail1234.ts.net"}))
    with TestClient(create_app(named), client=("127.0.0.1", 1)) as other:
        assert other.get("/health", headers={"Host": "box.tail1234.ts.net:65535"}).status_code == 200


def test_the_published_manual_shows_nothing_of_the_machine_it_is_built_on(tmp_path):
    from tokenia import site

    text, page = site.page()
    assert text.startswith("# Tokenia API manual\n\n> The reference for a default install")
    assert str(Path.home()) not in text + page and "~/.local/share/tokenia" in text
    assert "status(); setInterval" not in page and "| `claude` | agent |" in text
    assert site.main([str(tmp_path / "out")]) == 0 and (tmp_path / "out" / "manual" / "index.html").exists()
    front = (tmp_path / "out" / "index.html").read_text()
    assert 'href="manual/"' in front and "pipx install" in front and str(Path.home()) not in front


def test_other_accounts_on_this_machine_need_a_key(env, monkeypatch):
    c = env.client
    monkeypatch.setattr("tokenia.peers.owner", lambda client, server: os.getuid() + 1)
    assert c.get("/v1/sessions").status_code == 401
    assert c.get("/health").status_code == 200  # open to every allowed caller
    with TestClient(create_app(replace(env.config, api_keys={LAPTOP_KEY: "other"})),
                    client=("127.0.0.1", 50001)) as other:
        assert other.get("/v1/sessions", headers={"Authorization": f"Bearer {LAPTOP_KEY}"}).status_code == 200
    monkeypatch.setattr("tokenia.peers.owner", lambda client, server: None)  # loopback, owner unknown
    assert c.get("/v1/sessions").status_code == 401
    with TestClient(create_app(replace(env.config, keyless_other_users=True)), client=("127.0.0.1", 50001)) as old:
        assert old.get("/v1/sessions").status_code == 200


def test_the_owner_of_a_real_local_connection_is_found():
    import socket

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen()
    client = socket.create_connection(server.getsockname())
    try:
        assert real_owner(client.getsockname(), server.getsockname()) == os.getuid()
        assert real_owner(("10.9.9.9", 1234), server.getsockname()) is None  # not a socket here
    finally:
        client.close()
        server.close()

