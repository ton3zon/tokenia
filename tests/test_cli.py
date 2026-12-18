"""The tokenia command: install, uninstall, and the service commands' guards (systemctl faked)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from tokenia import cli


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(cli, "CONFIG_DIR", tmp_path / ".configs" / "tokenia")  # never your own config
    calls = []
    state = {"ActiveState": "inactive", "LoadState": "loaded", "UnitFileState": "enabled", "MainPID": "0"}

    def systemctl(*args, check=True):
        calls.append(args)
        if args[0] in ("start", "restart"):
            state["ActiveState"] = "active"
        if args[0] == "stop":
            state["ActiveState"] = "inactive"
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(cli, "systemctl", systemctl)
    monkeypatch.setattr(cli, "unit_state", lambda: dict(state))
    monkeypatch.setattr(cli, "check_config", lambda: None)
    monkeypatch.setattr(cli, "wait_until_up", lambda: None)
    health = {"status": "ok", "running": 0, "models": {}}
    models = {"data": [
        {"id": "claude", "type": "agent", "vendor": "claude", "model": "opus", "effort": "high", "status": "ready"},
        {"id": "cursor", "type": "agent", "vendor": "cursor", "model": None, "status": "unavailable",
         "problem": "agent is not installed"},
        {"id": "image-local", "type": "image", "provider": "local", "model": "qwen", "status": "unloaded"}]}
    answers = {"/health": health, "/v1/models": models, "/v1/sessions": {"data": []}}
    monkeypatch.setattr(cli, "get", lambda path, timeout=3: answers.get(path))
    return SimpleNamespace(path=tmp_path, calls=calls, state=state, health=health, answers=answers)


def test_help(capsys):
    assert cli.main([]) == 0 and "tokenia start" in capsys.readouterr().out
    assert cli.main(["--help"]) == 0 and "tokenia status" in capsys.readouterr().out


def test_install_and_uninstall(home):
    assert cli.main(["install"]) == 0
    command, unit = home.path / ".local/bin/tokenia", home.path / ".config/systemd/user/tokenia.service"
    assert command.stat().st_mode & 0o111 and str(cli.REPO) in command.read_text()
    assert "-m tokenia run" in unit.read_text() and f"WorkingDirectory={cli.REPO}" in unit.read_text()
    assert ("enable", "tokenia.service") in home.calls and ("start", "tokenia.service") in home.calls
    assert cli.main(["install"]) == 0  # again: replaces its own files

    assert cli.main(["uninstall"]) == 0
    assert not command.exists() and not unit.exists() and ("stop", "tokenia.service") in home.calls


def test_install_without_a_systemd_user_session(home, monkeypatch, capsys):
    monkeypatch.setattr(cli, "systemctl", lambda *args, check=True: subprocess.CompletedProcess(args, 1, "", "no bus"))
    assert cli.main(["install"]) == 0
    out = capsys.readouterr().out
    assert f"Installed {home.path / '.local/bin/tokenia'}." in out and "run `tokenia run` yourself" in out
    assert not (home.path / ".config/systemd/user/tokenia.service").exists()


def test_install_leaves_strangers_alone(home, capsys):
    command = home.path / ".local/bin/tokenia"
    command.parent.mkdir(parents=True)
    command.write_text("#!/bin/sh\necho another tool\n")
    assert cli.main(["install"]) == 1 and "isn't Tokenia's" in capsys.readouterr().err
    assert command.read_text() == "#!/bin/sh\necho another tool\n"

    pipx = "#!/venv/bin/python\nfrom tokenia.cli import main\nmain()\n"  # pipx's own command: kept, install goes on
    command.write_text(pipx)
    assert cli.main(["install"]) == 0 and command.read_text() == pipx


def test_stop_and_restart_wait_for_running_turns(home, capsys):
    home.state["ActiveState"] = "active"
    home.health["running"] = 2
    assert cli.main(["stop"]) == 1 and "2 turn(s) running" in capsys.readouterr().err
    assert cli.main(["restart"]) == 1 and not home.calls
    assert cli.main(["stop", "--force"]) == 0 and ("stop", "tokenia.service") in home.calls


def test_a_broken_config_leaves_the_service_alone(home, monkeypatch, capsys):
    def broken():
        raise cli.Failure("the config has a problem, so nothing was changed: bad port")
    monkeypatch.setattr(cli, "check_config", broken)
    home.state["ActiveState"] = "active"
    assert cli.main(["restart"]) == 1 and "bad port" in capsys.readouterr().err and not home.calls


def test_status(home, capsys):
    assert cli.main(["status"]) == 0 and "foreground" in capsys.readouterr().out  # `tokenia run` answers
    health = home.answers.pop("/health")
    assert cli.main(["status"]) == 3 and "inactive" in capsys.readouterr().out
    home.answers["/health"] = health
    home.state["ActiveState"] = "active"
    assert cli.main(["status"]) == 0
    out = capsys.readouterr().out
    assert "0 running · 0 sessions" in out
    lines = [line.split() for line in out.splitlines()]
    assert ["claude", "agent", "ready", "claude", "opus", "(effort", "high)"] in lines
    assert ["cursor", "agent", "unavailable", "cursor", "–", "(agent", "is", "not", "installed)"] in lines
    assert ["image-local", "image", "unloaded", "local", "qwen"] in lines
    home.state["LoadState"] = "not-found"
    home.answers.pop("/health")
    assert cli.main(["status"]) == 3 and "not installed" in capsys.readouterr().out


def test_open_runs_the_cli_with_the_sessions_setup(env, monkeypatch):
    import json

    c = env.client
    (env.tmp / "rules.md").write_text("Rule file.")
    session = c.post("/v1/sessions", json={
        "vendor": "claude", "name": "o", "workspace": str(env.workspace), "scope": [str(env.tmp / "extra")],
        "instructions": "Be kind.", "instruction_files": [str(env.tmp / "rules.md")],
        "mcp_servers": {"kb": {"url": "http://x/mcp", "headers": {"A": "secret"}}}}).json()
    monkeypatch.setattr(cli, "load_config", lambda: env.config)
    monkeypatch.setattr(cli, "get", lambda path, timeout=3: c.get(path).json())  # the service answers
    seen = []

    def call(method, path, body=None, timeout=300):
        seen.append((method, path))
        if method == "POST":
            assert c.get(f"/v1/sessions/{session['id']}").json()["open_in_terminal"] is False
        r = c.request(method, path, json=body)
        if r.status_code >= 400:
            raise cli.Failure(r.json()["error"]["message"])
        return r.json()

    monkeypatch.setattr(cli, "call", call)
    assert cli.main(["open", "o", "--", "--model", "opus"]) == 0
    run = env.calls()[-1]
    argv = run["argv"]
    assert "-p" not in argv and argv[-2:] == ["--model", "opus"] and run["cwd"] == str(env.workspace)
    assert ["--session-id", session["backend_session_id"]] == argv[argv.index("--session-id"):][:2]
    assert ["--add-dir", str(env.tmp / "extra")] == argv[argv.index("--add-dir"):][:2]
    assert run["system_prompt"] == "Be kind.\n\nRule file."
    assert run["mcp_config"]["mcpServers"]["kb"]["headers"] == {"A": "secret"} and run["mcp_file_mode"] == "0o600"
    assert "--strict-mcp-config" not in argv  # your own MCP servers stay too
    assert seen == [("POST", f"/v1/sessions/{session['id']}/hold"), ("DELETE", f"/v1/sessions/{session['id']}/hold")]
    assert not list(env.config.root.glob("open-*"))  # its private files are gone
    assert c.get("/v1/sessions/o").json()["open_in_terminal"] is False

    oc = c.post("/v1/sessions", json={"vendor": "opencode", "name": "oc", "workspace": str(env.workspace)}).json()
    assert cli.main(["open", "oc"]) == 0
    run = env.calls()[-1]
    assert run["argv"] == ["--standalone", "--session", oc["backend_session_id"]]
    settings = json.loads(Path(run["config_home"], "opencode", "opencode.json").read_text())
    assert settings["permission"] == "ask" and settings["model"].startswith("tokenia/")

    assert cli.main(["open", "nobody"]) == 1


def test_install_writes_the_commented_config_only_where_none_exists(tmp_path, monkeypatch):
    from tokenia import cli

    monkeypatch.setattr(cli, "CONFIG_DIR", tmp_path / "cfg")
    (tmp_path / "cfg").mkdir()
    (tmp_path / "cfg" / "opencode.toml").write_text("sandbox = \"\"\n")  # yours: kept
    written = cli.write_defaults()
    assert [p.name for p in written] == ["claude.toml", "codex.toml", "config.toml", "cursor.toml", "mcp.toml"]
    assert (tmp_path / "cfg" / "opencode.toml").read_text() == "sandbox = \"\"\n"
    assert "# max_concurrent = 8" in (tmp_path / "cfg" / "config.toml").read_text()
    assert oct((tmp_path / "cfg" / "config.toml").stat().st_mode & 0o777) == "0o600"
    assert cli.write_defaults() == []


def test_selftest_refuses_an_unknown_cli_and_sets_up_codex_for_a_terminal(home, capsys):
    from tokenia import selftest

    assert cli.main(["selftest", "nope"]) == 2 and "no such CLI: nope" in capsys.readouterr().err
    argv = selftest.terminal_command("codex", ["codex", "-C", "/w", "resume", "t1"], Path("/home/me/.local/w"))
    # An inline table: Codex splits a dotted key at every dot, even quoted (".local").
    assert argv[:5] == ["codex", "-c", "check_for_update_on_startup=false", "-c",
                        'projects={"/home/me/.local/w"={trust_level="trusted"}}']
    assert argv[5:] == ["-C", "/w", "resume", "t1"]
    assert selftest.ESCAPES.sub(b"", b"\x1b[1mYes,\x1b[1CI\x1b[1Ctrust this folder") == b"Yes,Itrustthisfolder"


def test_the_log_keeps_exceptions_without_their_message():
    import logging
    try:
        raise KeyError("a user's prompt")
    except KeyError:
        record = logging.LogRecord("uvicorn.error", logging.ERROR, __file__, 1, "Exception in %s", ("ASGI",),
                                   __import__("sys").exc_info())
    assert cli.no_crash_messages(record) and record.exc_info is None
    text = record.getMessage()
    assert text.startswith("Exception in ASGI: KeyError") and "prompt" not in text and "test_cli.py" in text


def test_a_second_tokenia_on_the_same_data_or_port_changes_nothing(tmp_path, capsys):
    import fcntl
    import logging
    import socket

    taken = socket.socket()
    taken.bind(("127.0.0.1", 0))
    port = taken.getsockname()[1]
    (tmp_path / "config.toml").write_text(f'[storage]\nroot = "{tmp_path / "data"}"\n')
    (tmp_path / "data" / "tmp").mkdir(parents=True)
    (tmp_path / "data" / "tmp" / "resp_1-private").mkdir()  # a running turn's folder
    handlers = logging.getLogger().handlers[:]
    try:
        assert cli.main(["run", "--config", str(tmp_path / "config.toml"), "--port", str(port)]) == 1
        assert f"can't listen on 127.0.0.1:{port}" in capsys.readouterr().err
        with open(tmp_path / "data" / "tokenia.lock", "a+") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            held.truncate(0), held.write("4242"), held.flush()  # what a running Tokenia writes
            assert cli.main(["run", "--config", str(tmp_path / "config.toml"), "--port", str(port)]) == 1
            assert "another Tokenia (pid 4242)" in capsys.readouterr().err
    finally:
        logging.getLogger().handlers[:] = handlers
        taken.close()
    assert (tmp_path / "data" / "tmp" / "resp_1-private").exists()

