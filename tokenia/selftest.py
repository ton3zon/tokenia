"""`tokenia selftest [cli …]`: check, through the running service, that what Tokenia does with each
CLI still works with the version installed. Run it after a CLI upgrades. Each CLI gets a throwaway
session on its cheapest model, deleted at the end whatever happens: a few cents of tokens.

Checks: a turn (its usage), its activity (the steps it streams), its context fill, a message sent mid-turn, history, compacting,
noticing the conversation open in a terminal (the CLI started in a pseudo-terminal), and deleting
(the conversation must be gone from the CLI). A check fails, is n/a (the CLI can't), or is off
([internals] switch); the exit code is 1 if any failed."""

from __future__ import annotations

import fcntl
import json
import os
import pty
import re
import shutil
import signal
import struct
import subprocess
import sys
import termios
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

VENDORS = ("claude", "codex", "cursor", "opencode")
TERMINAL_SECONDS = 45  # for a CLI started in a terminal to be noticed
RELEASE_SECONDS = 150  # and to be let go once it quits (Codex's service keeps a conversation a minute)
TURN = ("Use your shell tool to run exactly this command: ls -a\n"
        "Then reply with just the word: done")
STEERED = ("Use your shell tool to run exactly this command: sleep 20\n"
           "When it has finished, reply with the secret word if anyone told you one, else with just: none")
WORD = "pineapple"


class Http:
    def __init__(self, base: str) -> None:
        self.base = base

    def __call__(self, method: str, path: str, body: dict[str, Any] | None = None,
                 timeout: float = 600) -> tuple[int, Any]:
        request = urllib.request.Request(self.base + path, method=method,
                                         data=json.dumps(body).encode() if body is not None else None,
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as exc:
            try:
                return exc.code, json.load(exc)
            except ValueError:
                return exc.code, {}

    def stream(self, path: str, body: dict[str, Any], timeout: float = 900) -> list[dict[str, Any]]:
        request = urllib.request.Request(self.base + path, method="POST", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        events = []
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for raw in response:
                line = raw.decode(errors="replace").strip()
                if line.startswith("data: ") and line != "data: [DONE]":
                    events.append(json.loads(line[6:]))
        return events


def reply_text(response: dict[str, Any]) -> str:
    return "".join(part.get("text") or "" for item in response.get("output") or [] for part in item.get("content") or [])


def error_code(body: Any) -> str:
    error = (body or {}).get("error") or {}
    return str(error.get("code") or error.get("message") or "")[:200]


class Check:
    """One CLI's checks and their results: (name, "ok" | "FAIL" | "n/a" | "off", note)."""

    def __init__(self, vendor: str, model: str, http: Http, workspace: Path, off: frozenset[str],
                 say: Callable[[str], None]):
        self.vendor, self.model, self.http, self.workspace, self.off, self.say = vendor, model, http, workspace, off, say
        self.results: list[tuple[str, str, str]] = []
        self.session: dict[str, Any] | None = None

    def note(self, name: str, result: str, detail: str = "") -> None:
        self.results.append((name, result, detail))
        self.say(f"{self.vendor:<8} {name:<9} {result:<4} {detail}")

    def run(self) -> None:
        self.workspace.mkdir(parents=True, exist_ok=True)
        try:
            status, made = self.http("POST", "/v1/sessions", {"vendor": self.vendor, "workspace": str(self.workspace),
                                                               "name": f"selftest-{self.vendor}-{os.getpid()}"})
            if isinstance(made, dict) and made.get("id"):
                self.session = made  # deleted at the end, whatever happens
            if status not in (200, 201):
                return self.note("session", "FAIL", f"{status} {error_code(made)}")
            for name, step in (("turn", self.turn), ("input", self.input), ("history", self.history),
                               ("compact", self.compact), ("terminal", self.terminal)):
                try:
                    step()
                except Exception as exc:  # one broken check doesn't stop the others
                    self.note(name, "FAIL", f"{type(exc).__name__}: {exc}")
        finally:
            self.erase()
            shutil.rmtree(self.workspace, ignore_errors=True)
            if self.vendor == "cursor":  # its folder for the workspace: the trust mark given in the terminal
                from .agents.cursor_files import project_folder
                shutil.rmtree(project_folder(str(self.workspace)), ignore_errors=True)

    def turn(self) -> None:
        from .agents import VENDORS

        vendor = VENDORS[self.vendor]
        events = self.http.stream("/v1/responses", {"model": self.model, "conversation": self.session["id"],
                                                    "input": TURN, "stream": True})
        done = next((e["response"] for e in events if e.get("type") in ("response.completed", "response.failed")), None)
        if not done or done.get("status") != "completed":
            return self.note("turn", "FAIL", f"status {done and done.get('status')}: {error_code(done)}")
        usage = done.get("usage") or {}
        if not usage.get("input_tokens"):
            self.note("turn", "FAIL", f"no tokens in its usage: {usage}")
        else:
            self.note("turn", "ok", f"{usage['input_tokens']} tokens in, {usage.get('output_tokens')} out")
        kinds = [(e.get("item") or {}).get("kind") for e in events if e.get("type") == "response.output_item.added"]
        if not vendor.shows_activity:
            self.note("activity", "n/a", "the adapter shows no steps")
        else:
            self.note("activity", "ok" if "command" in kinds else "FAIL",
                      f"{len([k for k in kinds if k])} steps" + ("" if "command" in kinds else ", no command"))
        if not vendor.tells_context:
            self.note("context", "n/a", "the CLI doesn't tell")
        elif usage.get("context_tokens") is None and "context" in self.off:
            self.note("context", "off")
        else:
            ok = usage.get("context_tokens") is not None and usage.get("context_window") is not None
            self.note("context", "ok" if ok else "FAIL", f"{usage.get('context_tokens')} of {usage.get('context_window')}")

    def input(self) -> None:
        status, turn = self.http("POST", "/v1/responses", {"model": self.model, "conversation": self.session["id"],
                                                          "input": STEERED, "background": True})
        if status not in (200, 201, 202):
            return self.note("input", "FAIL", f"{status} {error_code(turn)}")
        time.sleep(3)
        status, sent = self.http("POST", f"/v1/responses/{turn['id']}/input", {"input": f"The secret word is {WORD}."})
        if status != 200:
            self.http("POST", f"/v1/responses/{turn['id']}/cancel")
            self.wait(turn["id"])
            if status == 501:
                return self.note("input", "n/a", "the CLI can't take a message mid-turn")
            return self.note("input", "FAIL", f"{status} {error_code(sent)}")
        done = self.wait(turn["id"])
        if done.get("status") != "completed":
            return self.note("input", "FAIL", f"the turn ended {done.get('status')}: {error_code(done)}")
        said = reply_text(done)
        self.note("input", "ok" if WORD in said.lower() else "FAIL", "" if WORD in said.lower() else f"replied {said[:80]!r}")

    def wait(self, response_id: str, seconds: float = 600) -> dict[str, Any]:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            _, got = self.http("GET", f"/v1/responses/{response_id}")
            if got.get("status") not in ("queued", "in_progress"):
                return got
            time.sleep(2)
        self.http("POST", f"/v1/responses/{response_id}/cancel")
        return {"status": "timed out"}

    def history(self) -> None:
        status, found = self.http("GET", f"/v1/sessions/{self.session['id']}/history?limit=10")
        if status == 501:
            return self.note("history", "off")
        typed = [e.get("user") or "" for e in (found or {}).get("data") or []]
        ok = status == 200 and any(TURN in text for text in typed)
        self.note("history", "ok" if ok else "FAIL", f"{len(typed)} exchanges" if ok else f"{status}: {typed!r}"[:200])

    def compact(self) -> None:
        status, done = self.http("POST", f"/v1/sessions/{self.session['id']}/compact", {"model": self.model})
        if status == 501:
            return self.note("compact", "n/a", "the CLI can't compact on request")
        if status != 200 or done.get("status") != "completed":
            return self.note("compact", "FAIL", f"{status} {done.get('status')}: {error_code(done)}")
        self.note("compact", "ok", f"context now {(done.get('usage') or {}).get('context_tokens')}")

    def terminal(self) -> None:
        from .agents import VENDORS, RunSpec, Vendor
        from .config import load_config

        vendor = VENDORS[self.vendor]
        if type(vendor).window is Vendor.window:
            return self.note("terminal", "n/a", "the CLI shows no sign of a window")
        if "terminal" in self.off:
            return self.note("terminal", "off")
        config = load_config()
        spec = RunSpec(vendor=self.vendor, model="", effort=None, prompt="", workspace=str(self.workspace), scope=[],
                       instructions=None, extra_access="none", resume_id=self.session["backend_session_id"],
                       timeout=0, interactive=True)
        argv = terminal_command(self.vendor, vendor.interactive(spec, config.executables[self.vendor]), self.workspace)
        process, master = start_in_terminal(argv, self.workspace)
        try:
            seen = self.until(lambda where: where is not None, TERMINAL_SECONDS)
        finally:
            stop_in_terminal(process, master)
        if not seen:
            return self.note("terminal", "FAIL", f"`{argv[0]} …` open for {TERMINAL_SECONDS}s, not noticed")
        released = self.until(lambda where: where is None, RELEASE_SECONDS)
        self.note("terminal", "ok" if released else "FAIL", f"pid {seen['pid']}" if released else "never let go")

    def until(self, wanted: Callable[[Any], bool], seconds: float) -> Any:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            _, got = self.http("GET", f"/v1/sessions/{self.session['id']}")
            where = (got or {}).get("terminal")
            if wanted(where):
                return where or True
            time.sleep(1)
        return None

    def erase(self) -> None:
        if not self.session:
            return
        status, gone = self.http("DELETE", f"/v1/sessions/{self.session['id']}")
        if status != 200:
            return self.note("erase", "FAIL", f"the session is left: {status} {error_code(gone)}")
        if "erase" in self.off:
            return self.note("erase", "off", "the CLI's conversation is left")
        status, back = self.http("POST", "/v1/sessions", {"id": self.session["id"], "workspace": str(self.workspace)})
        if status == 404:
            return self.note("erase", "ok")
        if status == 501:
            return self.note("erase", "n/a", "import is off, so it can't be checked")
        if status in (200, 201):  # still there: drop the record again (it is shared now, so the conversation stays)
            self.http("DELETE", f"/v1/sessions/{back['id']}")
        self.note("erase", "FAIL", f"the conversation is still in the CLI ({status} on import)")


# A terminal's answers to what a TUI asks it on starting (Codex waits for them): the cursor's
# position, what the terminal is, its colours, its keyboard mode.
QUERIES = {b"\x1b[6n": b"\x1b[1;1R", b"\x1b[c": b"\x1b[?62c", b"\x1b[?u": b"\x1b[?0u",
           b"\x1b]10;?\x1b\\": b"\x1b]10;rgb:ffff/ffff/ffff\x1b\\", b"\x1b]11;?\x1b\\": b"\x1b]11;rgb:0000/0000/0000\x1b\\"}
# What a person would answer in a new folder: Claude's and Cursor's "trust this folder?" (matched
# on the screen's text without escapes and spaces: a TUI often moves the cursor between words).
DIALOGS = {b"Yes,Itrustthisfolder": b"\x1b[B\r", b"Trustthisworkspace": b"a"}
ESCAPES = re.compile(rb"\x1b\[[0-9;?<>=]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b.|\s")


def terminal_command(vendor: str, argv: list[str], workspace: Path) -> list[str]:
    """Codex takes its answers as options: no update prompt, the folder trusted."""
    if vendor == "codex":
        return [argv[0], "-c", "check_for_update_on_startup=false",
                # An inline table: Codex splits a dotted key at every dot, quoted or not (~/.local/...).
                "-c", f'projects={{{json.dumps(str(workspace))}={{trust_level="trusted"}}}}', *argv[1:]]
    return argv


def start_in_terminal(argv: list[str], cwd: Path) -> tuple[subprocess.Popen[bytes], int]:
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 120, 0, 0))
    process = subprocess.Popen(argv, cwd=cwd, stdin=slave, stdout=slave, stderr=slave, start_new_session=True,
                               env={**os.environ, "TERM": "xterm-256color"})
    os.close(slave)

    def follow() -> None:  # read what it shows (so it never blocks), answer as a terminal and a person would
        answered: set[bytes] = set()
        shown = b""
        try:
            while chunk := os.read(master, 65536):
                for query, answer in QUERIES.items():
                    if query in chunk:
                        os.write(master, answer)
                shown = (shown + chunk)[-16384:]
                text = ESCAPES.sub(b"", shown)
                for dialog, keys in DIALOGS.items():
                    if dialog in text and dialog not in answered:
                        answered.add(dialog)
                        time.sleep(0.5)
                        os.write(master, keys)
        except OSError:
            pass

    threading.Thread(target=follow, daemon=True).start()
    return process, master


def stop_in_terminal(process: subprocess.Popen[bytes], master: int) -> None:
    for sig, wait in ((signal.SIGTERM, 5), (signal.SIGKILL, 5)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        try:
            process.wait(wait)
            break
        except subprocess.TimeoutExpired:
            continue
    try:
        os.close(master)
    except OSError:
        pass


def run(vendors: list[str], base: str) -> int:
    from .config import load_config

    unknown = [v for v in vendors if v not in VENDORS]
    if unknown:
        print(f"tokenia: no such CLI: {', '.join(unknown)} (one of {', '.join(VENDORS)})", file=sys.stderr)
        return 2
    try:
        config = load_config()
    except ValueError as exc:
        print(f"tokenia: the config is wrong: {exc}", file=sys.stderr)
        return 1
    http = Http(base)
    status, models = http("GET", "/v1/models")
    if status != 200:
        problem = (models.get("error") or {}).get("message") if isinstance(models, dict) else None
        print(f"tokenia: the service answered {status}: {problem}" if status and problem else
              "tokenia: the service isn't answering; start it with `tokenia start`", file=sys.stderr)
        return 1
    # Each CLI's fast model if it has one ready (a -flash one), else its first ready model.
    ready: dict[str, list[str]] = {}
    for m in models.get("data") or []:
        if m.get("type") == "agent" and m.get("status") == "ready":
            ready.setdefault(m["vendor"], []).append(m["id"])
    picked = {vendor: next((i for i in ids if i.endswith("-flash")), ids[0]) for vendor, ids in ready.items()}
    lock = threading.Lock()

    def say(line: str) -> None:
        with lock:
            print(line, flush=True)

    checks = []
    for vendor in vendors or list(VENDORS):
        if vendor not in picked:
            say(f"{vendor:<8} skipped: none of its models is ready (see `tokenia status`)")
            continue
        root = config.root / "selftest" / vendor
        checks.append(Check(vendor, picked[vendor], http, root, config.internals_off.get(vendor, frozenset()), say))
    threads = [threading.Thread(target=c.run) for c in checks]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    shutil.rmtree(config.root / "selftest", ignore_errors=True)
    failed = [(c.vendor, name, note) for c in checks for name, result, note in c.results if result == "FAIL"]
    print(f"\n{len(failed)} failed" + "".join(f"\n  {v} {name}: {note}" for v, name, note in failed) if failed
          else "\nall passed")
    return 1 if failed else 0
