"""The ``tokenia`` command: run the server, and start, stop and check it as a systemd user service."""

from __future__ import annotations

import argparse
import fcntl
import json
import logging
import logging.handlers
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from . import keys
from .config import CONFIG_DIR, DEFAULT_PORT, DEFAULT_ROOT, load_config, local_url
from .errors import crash_report

UNIT = "tokenia.service"
REPO = Path(__file__).resolve().parent.parent
MARK = "# Written by `tokenia install`."

HELP = f"""\
tokenia - one API for the coding agents and models on this machine

USAGE
  tokenia start             Start the service (checks the config first)
  tokenia stop [--force]    Stop it; refuses while turns are running, unless --force
  tokenia restart [--force] Restart it, e.g. after editing the config
  tokenia status            Is it running, and what it is doing
  tokenia logs [-f] [-n N]  The last N lines of its log (-f: keep following)
  tokenia sessions          The sessions, by id (<cli>:<its conversation id>) and name
  tokenia open SESSION [-- ARGS]
                            Continue a session in the CLI itself, in its workspace, with its
                            instructions and MCP servers; API turns wait (409) until you quit.
                            ARGS go to the CLI, e.g. -- --model opus
  tokenia import CLI:ID [--name N] [--workspace DIR]
                            Make a session of a conversation you had in the CLI, e.g.
                            tokenia import claude:1389… --name docs
  tokenia selftest [CLI…]   Check that each CLI (claude codex cursor opencode; all by default)
                            still does what Tokenia relies on, e.g. after it upgrades: a
                            throwaway session on its cheapest model, deleted after (a few cents)
  tokenia keys add NAME     Make an API key for a device or another account and print it
                            (then restart); delete its line in keys.toml to take it back
  tokenia keys list         Names that have a key
  tokenia run [--port N] [--config FILE]
                            Run in the foreground (what the service runs); one Tokenia
                            per data folder: another config needs its own [storage] root
  tokenia install           Install this command and the service (starts at login; without
                            a systemd user session, the command and config templates only)
  tokenia uninstall         Remove both; config and data are kept
  tokenia -h, --help        Show this help

FILES
  Config   {CONFIG_DIR}/ (config.toml, <platform>.toml, providers/<name>.toml, keys.toml, mcp.toml)
  Data     {DEFAULT_ROOT}/ (or [storage] root), logs in its log/ folder
  Manual   http://localhost:{DEFAULT_PORT}/help (or your [server] port), once running

A turn still running when the service stops fails. Startup errors (e.g. a bad
config) are in: journalctl --user -u {UNIT}
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tokenia", usage="tokenia COMMAND [options]", add_help=False)
    parser.add_argument("-h", "--help", action="store_true")
    commands = parser.add_subparsers(dest="command")
    run = commands.add_parser("run", add_help=False)
    run.add_argument("--config", type=Path, default=CONFIG_DIR / "config.toml")
    run.add_argument("--port", type=int)
    commands.add_parser("start", add_help=False)
    for name in ("stop", "restart", "uninstall"):
        commands.add_parser(name, add_help=False).add_argument("--force", action="store_true")
    commands.add_parser("status", add_help=False)
    log = commands.add_parser("logs", add_help=False)
    log.add_argument("-f", "--follow", action="store_true")
    log.add_argument("-n", "--lines", type=int, default=50)
    key = commands.add_parser("keys", add_help=False)
    key.add_argument("action", choices=["add", "list"])
    key.add_argument("name", nargs="?")
    commands.add_parser("install", add_help=False)
    commands.add_parser("sessions", add_help=False)
    opener = commands.add_parser("open", add_help=False)
    opener.add_argument("session")
    opener.add_argument("rest", nargs=argparse.REMAINDER)
    importer = commands.add_parser("import", add_help=False)
    importer.add_argument("id")
    importer.add_argument("--name")
    importer.add_argument("--workspace")
    commands.add_parser("selftest", add_help=False).add_argument("clis", nargs="*")

    args = parser.parse_args(argv)
    if args.help or not args.command:
        print(HELP, end="")
        return 0
    try:
        return COMMANDS[args.command](args)
    except Failure as exc:
        print(f"tokenia: {exc}", file=sys.stderr)
        return 1


class Failure(Exception):
    pass


# The server --------------------------------------------------------------------


def no_crash_messages(record: logging.LogRecord) -> bool:
    """Exceptions go in the log by type and place only (uvicorn and libraries log them whole): their
    message may quote a prompt or an answer."""
    if record.exc_info and record.exc_info[1] is not None:
        record.msg, record.args = f"{record.getMessage()}: {crash_report(record.exc_info[1])}", None
        record.exc_info = record.exc_text = None
    return True


def run(args: argparse.Namespace) -> int:
    import uvicorn

    from .app import create_app

    try:
        config = load_config(args.config.expanduser(), port=args.port)
    except Exception as exc:
        raise Failure(f"{args.config}: {exc}") from None
    config.root.mkdir(parents=True, exist_ok=True, mode=0o700)
    config.log_dir.mkdir(exist_ok=True, mode=0o700)
    handler = logging.handlers.RotatingFileHandler(
        config.log_dir / "tokenia.log", maxBytes=config.log_max_bytes, backupCount=config.log_files
    )
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    handler.addFilter(no_crash_messages)
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(logging.INFO)
    # httpx logs every request's full URL, query string included (signed download links).
    logging.getLogger("httpx").setLevel(logging.WARNING)
    # Before startup changes anything (it clears tmp/ and fails the turns it finds running): one Tokenia
    # per data folder, and the port is ours.
    lock = open(config.root / "tokenia.lock", "a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.seek(0)
        raise Failure(f"another Tokenia (pid {lock.read().strip() or '?'}) runs on {config.root}; "
                      "give this one its own [storage] root") from None
    lock.seek(0), lock.truncate(), lock.write(str(os.getpid())), lock.flush()
    listener = socket.socket(socket.AF_INET6 if ":" in config.host else socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        listener.bind((config.host, config.port))
    except OSError as exc:
        raise Failure(f"can't listen on {config.host}:{config.port}: {exc.strerror or exc}") from None
    print(f"Tokenia on http://{config.host}:{config.port}, logs in {config.log_dir}", file=sys.stderr)
    server = uvicorn.Server(uvicorn.Config(
        create_app(config), host=config.host, port=config.port, log_config=None, access_log=False,
        # Callers keep connections open between polls (some poll every few seconds); uvicorn's
        # default of 5 s would close one just as it is reused ("Server disconnected").
        timeout_keep_alive=75))
    server.run(sockets=[listener])
    return 0 if server.started else 1


# The service -------------------------------------------------------------------


def systemctl(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    try:
        done = subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True)
    except FileNotFoundError:
        done = subprocess.CompletedProcess(["systemctl"], 1, "", "systemctl is not installed")
    if check and done.returncode != 0:
        raise Failure(done.stderr.strip() or f"systemctl {' '.join(args)} failed")
    return done


def unit_state() -> dict[str, str]:
    out = systemctl("show", UNIT, "-p", "ActiveState,MainPID,ActiveEnterTimestamp,UnitFileState,LoadState",
                    check=False).stdout
    return dict(line.split("=", 1) for line in out.splitlines() if "=" in line)


def active() -> bool:
    return unit_state().get("ActiveState") in ("active", "activating", "reloading")


def address() -> str:
    """Where this machine reaches the service (from here no API key is needed)."""
    try:
        config = load_config()
    except Exception:
        return f"http://127.0.0.1:{DEFAULT_PORT}"
    return local_url(config.host, config.port)


def get(path: str, timeout: float = 3) -> Any:
    try:
        with urllib.request.urlopen(address() + path, timeout=timeout) as response:
            return json.load(response)
    except Exception:
        return None


def call(method: str, path: str, body: dict[str, Any] | None = None, timeout: float = 300) -> Any:
    """A request to the running service; its error message becomes a Failure."""
    request = urllib.request.Request(address() + path, method=method, data=json.dumps(body or {}).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        try:
            message = json.load(exc)["error"]["message"]
        except Exception:
            message = f"HTTP {exc.code}"
        raise Failure(message) from None
    except OSError as exc:
        raise Failure(f"the service isn't answering ({exc}); start it with `tokenia start`") from None


def check_config() -> None:
    try:
        load_config()
    except Exception as exc:
        raise Failure(f"the config has a problem, so nothing was changed: {exc}") from None


def refuse_if_busy(force: bool, doing: str) -> None:
    health = get("/health") or {}
    running = health.get("running", 0)
    if running and not force:
        raise Failure(f"{running} turn(s) running; {doing} would fail them. Wait, or add --force.")


def wait_until_up(seconds: float = 90) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if (get("/health", timeout=2) or {}).get("status") == "ok":
            print(f"tokenia: running on {address()}")
            return
        if unit_state().get("ActiveState") == "failed":
            break
        time.sleep(1)
    journal = subprocess.run(["journalctl", "--user", "-u", UNIT, "-n", "15", "--no-pager", "-o", "cat"],
                             capture_output=True, text=True).stdout
    raise Failure(f"it did not come up. Last lines of its journal:\n{journal.rstrip()}")


def start(args: argparse.Namespace) -> int:
    if unit_state().get("LoadState") != "loaded":
        raise Failure("the service isn't installed: run `tokenia install`")
    if active():
        print(f"tokenia: already running on {address()}")
        return 0
    check_config()
    systemctl("start", UNIT)
    wait_until_up()
    return 0


def stop(args: argparse.Namespace) -> int:
    if not active():
        print("tokenia: not running")
        return 0
    refuse_if_busy(args.force, "stopping")
    systemctl("stop", UNIT)
    print("tokenia: stopped")
    return 0


def restart(args: argparse.Namespace) -> int:
    if unit_state().get("LoadState") != "loaded":
        raise Failure("the service isn't installed: run `tokenia install`")
    check_config()
    if active():
        refuse_if_busy(args.force, "restarting")
    systemctl("restart", UNIT)
    wait_until_up()
    return 0


def status(args: argparse.Namespace) -> int:
    state = unit_state()
    health = get("/health")
    if state.get("LoadState") == "loaded" and state.get("ActiveState") == "active":
        autostart = "starts at login" if state.get("UnitFileState") == "enabled" else "doesn't start at login"
        print(f"tokenia: running (pid {state.get('MainPID')}, since {state.get('ActiveEnterTimestamp')}), {autostart}")
    elif health:  # `tokenia run`, not the service
        print("tokenia: running in the foreground (`tokenia run`), not as the service")
    elif state.get("LoadState") != "loaded":
        print("tokenia: not installed (run `tokenia install`)")
        return 3
    else:
        autostart = "starts at login" if state.get("UnitFileState") == "enabled" else "doesn't start at login"
        print(f"tokenia: {state.get('ActiveState', 'unknown')}, {autostart}")
        return 3
    if not health:
        print("  not answering yet (starting, or stuck: see `tokenia logs`)")
        return 0
    sessions = get("/v1/sessions") or {}
    try:
        config = load_config()
        logs, listens = str(config.log_dir / "tokenia.log"), f"{config.host}:{config.port}"
    except Exception:
        logs = listens = "?"
    rows = [
        ("address", f"listens on {listens} · manual: {address()}/help"),
        ("turns", f"{health.get('running', 0)} running · {len(sessions.get('data', []))} sessions"),
        ("logs", logs),
    ]
    for name, value in rows:
        print(f"  {name:<8} {value}")
    print()
    print_models((get("/v1/models") or {}).get("data") or
                 [{"id": model, "status": model_status} for model, model_status in health.get("models", {}).items()])
    return 0


def print_models(models: list[dict[str, Any]]) -> None:
    """One row per model: id, type, status, where it runs, the model inside (and why it is unavailable)."""
    rows = [("model", "type", "status", "runs on", "model inside")]
    for m in models:
        inside = m.get("model") or "–"
        if m.get("effort"):
            inside += f" (effort {m['effort']})"
        if m.get("problem"):
            inside += f" ({m['problem']})"
        rows.append((m["id"], m.get("type", ""), m.get("status", ""), m.get("vendor") or m.get("provider") or "", inside))
    widths = [max(len(row[i]) for row in rows) for i in range(4)]
    for row in rows:
        print("  " + "  ".join(cell.ljust(width) for cell, width in zip(row, widths)) + "  " + row[4])


def logs(args: argparse.Namespace) -> int:
    try:
        path = load_config().log_dir / "tokenia.log"
    except Exception as exc:
        raise Failure(f"the config has a problem: {exc}") from None
    if not path.exists():
        raise Failure(f"no log yet at {path}")
    os.execvp("tail", ["tail", "-n", str(max(args.lines, 0)), *(["-F"] if args.follow else []), str(path)])
    return 0  # not reached


def keys_command(args: argparse.Namespace) -> int:
    if args.action == "list":
        print("\n".join(sorted(keys.load_keys(keys.PATH).values())) or "no keys")
        return 0
    if not args.name:
        raise Failure("keys add needs a device name, e.g. tokenia keys add phone")
    print(keys.add(args.name))
    print("Restart to use it: tokenia restart", file=sys.stderr)
    return 0


# Sessions ----------------------------------------------------------------------


def sessions(args: argparse.Namespace) -> int:
    from .store import Store

    listed = (get("/v1/sessions") or {}).get("data")
    if listed is None:  # not running: read them from its database
        config = load_config()
        listed = Store(config.db_path).list_sessions() if config.db_path.exists() else []
    if not listed:
        print("no sessions")
        return 0
    rows = [("id", "name", "state", "workspace")]
    for s in listed:
        state = ("turn running" if s.get("active_response") else "open in a terminal" if s.get("open_in_terminal")
                 else "idle")
        rows.append((s["id"], s.get("name") or "–", state, s["workspace"]))
    widths = [max(len(row[i]) for row in rows) for i in range(3)]
    for row in rows:
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths)) + "  " + row[3])
    return 0


def import_session(args: argparse.Namespace) -> int:
    body = {"id": args.id, "name": args.name,
            "workspace": str(Path(args.workspace).expanduser().resolve()) if args.workspace else None}
    session = call("POST", "/v1/sessions", {k: v for k, v in body.items() if v is not None})
    print(f"session {session['id']}" + (f" ({session['name']})" if session.get("name") else "")
          + f" in {session['workspace']}")
    last = session.get("last_exchange")
    if last:
        reply = last["assistant"] if last["assistant"] is not None else "(no reply)"
        print(f"\nlast exchange:\n  you: {shorten(last['user'])}\n  {session['vendor']}: {shorten(reply)}")
    return 0


def selftest(args: argparse.Namespace) -> int:
    from .selftest import run as run_selftest

    return run_selftest(args.clis, address())


def shorten(text: str, width: int = 300) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1] + "…"


def open_session(args: argparse.Namespace) -> int:
    """Run the session's CLI here, interactively, set up as Tokenia's turns are."""
    from .agents import VENDORS, RunSpec
    from .runs import TurnError, join_instructions, read_instruction_files
    from .store import Store

    config = load_config()
    store = Store(config.db_path)
    session = store.get_session(args.session)
    if session is None:
        raise Failure(f"no session {args.session!r} (see `tokenia sessions`)")
    native = session["backend_session_id"]
    if not native:
        raise Failure("this session has no conversation yet: send it a turn first")
    vendor = VENDORS[session["vendor"]]
    model = ""
    if vendor.opens_on_chat_model:  # OpenCode is set up for one of Tokenia's chat models
        ids = [m for m in config.models.values() if m.vendor == session["vendor"]]
        last = store.last_model(session["id"])
        chosen = config.models.get(last) if last in config.models else (ids[0] if ids else None)
        model = chosen.model if chosen else ""
    try:
        instructions = join_instructions(session["instructions"], *read_instruction_files(session["instruction_files"],
                                                                                          config.max_instructions))
    except TurnError as exc:
        raise Failure(str(exc)) from None

    holding = get("/health") is not None  # the service, or `tokenia run`, is up: hold the session
    if holding:
        call("POST", f"/v1/sessions/{session['id']}/hold", {"pid": os.getpid()}, timeout=10)
    config.root.mkdir(parents=True, exist_ok=True, mode=0o700)
    private = Path(tempfile.mkdtemp(prefix="open-", dir=config.root))  # mode 700: instructions, MCP headers
    try:
        home = None
        if vendor.keeps_home:
            home = config.root / "agents" / session["id"].replace(":", "_")
            home.mkdir(parents=True, exist_ok=True, mode=0o700)
        spec = RunSpec(vendor=session["vendor"], model=model, effort=None, prompt="", workspace=session["workspace"],
                       scope=session["scope"], instructions=instructions, extra_access="none", resume_id=native,
                       timeout=0, thread_instructions=session.get("thread_instructions"),
                       home=str(home) if home else None, mcp_servers=session["mcp_servers"], private=str(private),
                       interactive=True)
        env = vendor.prepare(spec, config)
        extra = args.rest[1:] if args.rest[:1] == ["--"] else args.rest
        argv = vendor.interactive(spec, config.executables[session["vendor"]]) + extra
        if instructions and vendor.instructions_in_message:
            print(f"tokenia: {session['vendor']} gets the session's instructions with Tokenia's turns, not here.",
                  file=sys.stderr)
        previous = signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C is the CLI's, not ours
        try:
            return subprocess.run(argv, cwd=session["workspace"], env={**os.environ, **env}).returncode
        except FileNotFoundError:
            raise Failure(f"{argv[0]} is not installed") from None
        finally:
            signal.signal(signal.SIGINT, previous)
    finally:
        shutil.rmtree(private, ignore_errors=True)
        if holding:
            try:
                call("DELETE", f"/v1/sessions/{session['id']}/hold", timeout=10)
            except Failure:
                pass  # the service went away: its holds went with it


# Installing ------------------------------------------------------------------


def command_path() -> Path:
    return Path.home() / ".local" / "bin" / "tokenia"


def unit_path() -> Path:
    return Path.home() / ".config" / "systemd" / "user" / UNIT


def ours(path: Path) -> bool:
    """A file this command may replace or remove: one it wrote."""
    return path.is_file() and not path.is_symlink() and MARK in path.read_text(errors="replace")


def launcher() -> str:
    return (f"#!{sys.executable}\n{MARK} It runs the code in {REPO}.\n"
            f"import sys\nsys.path.insert(0, {str(REPO)!r})\nfrom tokenia.cli import main\nsys.exit(main())\n")


def service_path() -> str:
    """The PATH of the shell that installs the service, so it finds the CLIs where that shell does
    (~/.local/bin, nvm, ~/.opencode/bin...); `tokenia install` again after moving one."""
    folders = [str(Path.home() / ".local/bin")] + os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin").split(":")
    kept = list(dict.fromkeys(f for f in folders if f and '"' not in f and "\\" not in f))
    return ":".join(kept).replace("%", "%%")


def unit() -> str:
    return f"""\
{MARK} Manage it with: tokenia start | stop | restart | status
[Unit]
Description=Tokenia gateway for coding agents
Wants=network-online.target
After=network-online.target

[Service]
Type=simple
WorkingDirectory={REPO}
ExecStart={sys.executable} -m tokenia run
Restart=on-failure
RestartSec=5
TimeoutStopSec=30
Environment=PYTHONUNBUFFERED=1
Environment="PATH={service_path()}"

[Install]
WantedBy=default.target
"""


def write(path: Path, text: str, mode: int) -> None:
    if (path.exists() or path.is_symlink()) and not ours(path):
        raise Failure(f"{path} exists and isn't Tokenia's; move it away first")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    path.write_text(text)
    path.chmod(mode)


def write_defaults() -> list[Path]:
    """The commented config files (every setting, with its default), where none exist yet."""
    written = []
    CONFIG_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    for template in sorted((Path(__file__).parent / "defaults").glob("*.toml")):
        target = CONFIG_DIR / template.name
        if not target.exists():
            target.write_text(template.read_text())
            target.chmod(0o600)
            written.append(target)
    return written


def install(args: argparse.Namespace) -> int:
    for path in write_defaults():
        print(f"Wrote {path}: every setting, commented, with its default.")
    command = command_path()
    if command.exists() and not ours(command) and "tokenia.cli" in command.read_text(errors="replace"):
        # pip's or pipx's own `tokenia` command: keep it
        installed = "the service"
    else:
        write(command, launcher(), 0o755)
        installed = f"{command} and the service"
    if systemctl("show-environment", check=False).returncode != 0:
        if installed != "the service":
            print(f"Installed {command}.")
        print("No systemd user session here, so no service was installed: run `tokenia run` yourself "
              "(in a terminal, tmux, or your own supervisor).")
        return 0
    write(unit_path(), unit(), 0o644)
    systemctl("daemon-reload")
    systemctl("enable", UNIT)
    print(f"Installed {installed} ({unit_path()}); it starts at login.")
    if active():
        print("It is running the service file from before: `tokenia restart` to use the new one.")
    else:
        check_config()
        systemctl("start", UNIT)
        wait_until_up()
    return 0


def uninstall(args: argparse.Namespace) -> int:
    if active():
        refuse_if_busy(args.force, "uninstalling")
        systemctl("stop", UNIT)
    if unit_path().exists() or unit_path().is_symlink():
        if not ours(unit_path()):
            raise Failure(f"{unit_path()} isn't Tokenia's; left alone")
        systemctl("disable", UNIT, check=False)
        unit_path().unlink()
        systemctl("daemon-reload")
    if ours(command_path()):
        command_path().unlink()
    try:
        data = str(load_config().root)
    except Exception:
        data = "~/.local/share/tokenia"
    print(f"Removed the tokenia command and service. Kept: the config in {CONFIG_DIR} and the data in "
          f"{data} (delete those yourself if you want them gone).")
    return 0


COMMANDS = {
    "run": run, "start": start, "stop": stop, "restart": restart, "status": status, "logs": logs,
    "keys": keys_command, "install": install, "uninstall": uninstall,
    "sessions": sessions, "open": open_session, "import": import_session, "selftest": selftest,
}
