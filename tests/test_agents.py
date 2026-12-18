"""Unit tests: CLI command lines, stream parsers (on real captured output), model patterns."""

from __future__ import annotations

import json
import os
from pathlib import Path

from tokenia.agents import VENDORS, RunSpec
from tokenia.agents.models import newest

FIXTURES = Path(__file__).with_name("fixtures")


def spec(vendor: str, **changes) -> RunSpec:
    values = dict(vendor=vendor, model="m", effort="high", prompt="hi", workspace="/ws", scope=["/a"],
                  instructions="Be brief.", extra_access="none", resume_id=None, timeout=60)
    values.update(changes)
    return RunSpec(**values)


def feed(vendor: str, name: str):
    parser = VENDORS[vendor].parser(spec(vendor))
    text = []
    for line in (FIXTURES / name).read_text().splitlines():
        text += [piece for piece in parser.feed(json.loads(line)) if isinstance(piece, str)]
    return parser, "".join(text)


def test_newest_picks_highest_version_numerically():
    names = ["gpt-6.2-sol", "gpt-6.10-sol", "gpt-5.6-sol", "gpt-6-luna", "gpt-6.10-sol-fast"]
    assert newest("gpt-*-sol", names) == "gpt-6.10-sol"
    assert newest("gpt-*-luna", names) == "gpt-6-luna"
    assert newest("grok-*-high", names) is None
    assert newest("opus", []) == "opus"


def test_claude_command_by_access():
    claude = VENDORS["claude"]
    none = claude.command(spec("claude", private="/p"), "claude")
    assert none[:2] == ["claude", "-p"]
    assert ["--permission-mode", "acceptEdits"] == none[none.index("--permission-mode"):][:2]
    assert ["--add-dir", "/a"] == none[none.index("--add-dir"):][:2]
    assert ["--append-system-prompt-file", "/p/instructions.md"] == none[none.index("--append-system-prompt-file"):][:2]
    assert "Be brief." not in none  # instructions never go on the command line
    assert ["--system-prompt-snapshot", "off"] == none[none.index("--system-prompt-snapshot"):][:2]
    assert ["--effort", "high"] == none[none.index("--effort"):][:2]
    assert "--allowedTools" not in none and "--dangerously-skip-permissions" not in none
    ro = claude.command(spec("claude", extra_access="ro"), "claude")
    assert "WebFetch" in ro[ro.index("--allowedTools"):]
    yolo = claude.command(spec("claude", extra_access="yolo", resume_id="s1"), "claude")
    assert "--dangerously-skip-permissions" in yolo and "--permission-mode" not in yolo
    for argv in (none, ro, yolo):  # timers die with the turn; remote triggers and phone pushes act outside it
        off = argv[argv.index("--disallowedTools") + 1].split(",")
        assert {"CronCreate", "ScheduleWakeup", "Monitor", "RemoteTrigger", "PushNotification"} <= set(off)
    interactive = claude.interactive(spec("claude", resume_id="s1", interactive=True), "claude")
    assert "--disallowedTools" not in interactive  # tokenia open: a person is there, as in their own CLI


def test_claude_starts_a_conversation_under_the_sessions_id_then_resumes_it(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    claude = VENDORS["claude"]
    first = claude.command(spec("claude", resume_id="s1"), "claude")
    assert ["--session-id", "s1"] == first[first.index("--session-id"):][:2] and "--resume" not in first
    (tmp_path / ".claude/projects/-ws").mkdir(parents=True)
    (tmp_path / ".claude/projects/-ws/s1.jsonl").write_text('{"cwd": "/ws"}\n')
    later = claude.command(spec("claude", resume_id="s1"), "claude")
    assert ["--resume", "s1"] == later[later.index("--resume"):][:2] and "--session-id" not in later


def server_lines(text: str) -> list[dict]:
    return [json.loads(line) for line in text.splitlines()]


def test_codex_runs_on_its_app_server():
    codex = VENDORS["codex"]
    assert codex.command(spec("codex"), "codex") == ["codex", "app-server"]
    assert codex.command(spec("codex", extra_access="ro"), "codex") == ["codex", "app-server", "-c", 'web_search="live"']
    hello, ready, thread = server_lines(codex.stdin_text(spec("codex", ephemeral=True)))
    assert hello["method"] == "initialize" and ready["method"] == "initialized"
    assert thread["method"] == "thread/start" and thread["params"] == {
        "cwd": "/ws", "model": "m", "approvalPolicy": "never", "sandbox": "workspace-write", "ephemeral": True}
    thread = server_lines(codex.stdin_text(spec("codex", resume_id="t1", extra_access="yolo")))[-1]
    assert thread["method"] == "thread/resume" and thread["params"]["threadId"] == "t1"
    assert thread["params"]["sandbox"] == "danger-full-access"
    parser = codex.parser(spec("codex", resume_id="t1", extra_access="yolo"))
    parser.feed({"id": 2, "result": {"thread": {"id": "t1"}}})
    turn = json.loads(parser.outbox.pop())["params"]
    assert turn["sandboxPolicy"] == {"type": "dangerFullAccess"} and turn["effort"] == "high" and turn["cwd"] == "/ws"


def test_codex_resends_changed_instructions_on_resume():
    from tokenia.agents.base import message_text
    assert message_text(spec("codex")) == "[Instructions]\nBe brief.\n\n[Request]\nhi"
    assert message_text(spec("codex", instructions=None)) == "hi"
    same = spec("codex", resume_id="t1", thread_instructions="Be brief.")
    assert message_text(same) == "hi"
    changed = spec("codex", resume_id="t1", thread_instructions="Old rule.")
    assert message_text(changed).startswith("[Updated instructions: these replace any earlier ones]\nBe brief.")
    cleared = spec("codex", resume_id="t1", instructions=None, thread_instructions="Old rule.")
    assert "Earlier instructions no longer apply" in message_text(cleared)


def test_cursor_command_and_instructions():
    cursor = VENDORS["cursor"]
    none = cursor.command(spec("cursor"), "agent")
    assert ["--sandbox", "enabled"] == none[none.index("--sandbox"):][:2]
    assert "--yolo" not in none and "--force" not in none
    assert "--yolo" in cursor.command(spec("cursor", extra_access="yolo"), "agent")
    assert cursor.stdin_text(spec("cursor")) == "[Instructions]\nBe brief.\n\n[Request]\nhi"


def test_claude_parser_on_real_output():
    parser, text = feed("claude", "claude.jsonl")
    assert text == "pong"
    assert parser.session_id == "0cc0d9ab-325c-5f95-9ad4-72c0f88bf212"
    assert parser.usage.output_tokens == 4 and parser.usage.cached_tokens == 11837
    assert parser.error is None


def test_codex_parser_on_a_real_app_server_turn():
    parser = VENDORS["codex"].parser(spec("codex", instructions=None))
    text, steps = [], []
    for line in (FIXTURES / "codex_server.jsonl").read_text().splitlines():
        for piece in parser.feed(json.loads(line)):
            (text if isinstance(piece, str) else steps).append(piece)
    assert "".join(text) == "world" and parser.session_id and parser.error is None and not parser.takes_input
    assert [(p["kind"], p["status"], p["summary"]) for p in steps][2:] == [
        ("command", "in_progress", "printf hello > note.txt"), ("command", "completed", "printf hello > note.txt"),
        ("command", "in_progress", "ls missing_file"), ("command", "failed", "ls missing_file")]
    assert parser.usage.input_tokens > 0 and parser.context["window"] == 258400


def test_cursor_parser_on_real_output_skips_repeated_full_messages():
    parser, text = feed("cursor", "cursor.jsonl")
    assert text.startswith("The sea stretches toward the horizon")
    assert text.count("The sea stretches") == 1
    assert text.endswith("`).")
    assert parser.session_id
    assert parser.usage.output_tokens > 0


def test_opencode_command_runs_in_bwrap_unless_yolo():
    opencode = VENDORS["opencode"]
    new = opencode.command(spec("opencode", home="/h", sandbox="bwrap"), "opencode")
    assert new[:2] == ["bwrap", "--ro-bind"] and ["--tmpfs", "/tmp"] == new[new.index("--tmpfs"):][:2]
    for directory in ("/h", "/ws", "/a"):
        assert ["--bind", directory, directory] == new[new.index(directory) - 1:][:3]
    inner = new[new.index("--") + 1:]
    assert inner[:2] == ["opencode", "run"] and ["-m", "tokenia/m"] == inner[inner.index("-m"):][:2]
    assert "--title" in inner and "--session" not in inner
    yolo = opencode.command(spec("opencode", home="/h", sandbox="bwrap", extra_access="yolo", resume_id="ses_1"), "opencode")
    assert yolo[0] == "opencode" and ["--session", "ses_1"] == yolo[yolo.index("--session"):][:2]
    assert opencode.stdin_text(spec("opencode")) == "hi"  # instructions go in files, not the message


def test_opencode_prepare_writes_config_and_instructions(tmp_path):
    from dataclasses import replace

    from tokenia.config import load_config

    from conftest import home_setup

    config = load_config(home_setup(tmp_path / "cfg"))
    config = replace(config, opencode=replace(config.opencode, instructions="House rule.",
                                              settings={"mcp": {"kb": {"type": "local", "command": ["kb"]}}}))
    s = spec("opencode", model="chat-local", home=str(tmp_path / "h"),
             options={"chat_template_kwargs": {"enable_thinking": False}})
    env = VENDORS["opencode"].prepare(s, config)
    assert env["XDG_CONFIG_HOME"] == str(tmp_path / "h/config") and env["OPENCODE_FLAGS"] == "todo"
    settings = json.loads((tmp_path / "h/config/opencode/opencode.json").read_text())
    models = settings["provider"]["tokenia"]["models"]
    assert settings["model"] == "tokenia/chat-local" and settings["mcp"]["kb"]["command"] == ["kb"]
    assert models["chat-local"]["limit"]["context"] == 65536
    assert models["chat-local"]["options"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert "options" not in models["chat-free"] and models["chat-free"]["modalities"]["input"] == ["text", "image"]
    assert models["chat-pro"]["options"] == {"reasoning": {"effort": "high"}}
    assert models["chat-flash"]["options"] == {"reasoning": {"effort": "none"}}
    assert models["chat-flash"]["modalities"] == {"input": ["text", "image"], "output": ["text"]}
    assert models["chat-flash"]["limit"] == {"context": 262144, "output": 32768}
    assert settings["instructions"] == [str(tmp_path / "h/tokenia.md"), str(tmp_path / "h/instructions.md")]
    assert "execute tool" in (tmp_path / "h/tokenia.md").read_text()  # MCP configured
    VENDORS["opencode"].prepare(replace(s, instructions=None), config)
    assert not (tmp_path / "h/instructions.md").exists()


def test_opencode_parser_on_real_output():
    parser, text = feed("opencode", "opencode.jsonl")
    assert text.startswith("✅ Fixed the bug in `add()`")
    assert parser.session_id == "ses_x6dc24d87843e725856609db63"
    assert parser.usage.cached_tokens > 0 and parser.usage.output_tokens > 0
    assert parser.error is None


def test_opencode_parser_error_is_fatal_only_at_the_end():
    parser = VENDORS["opencode"].parser(spec("opencode"))
    parser.feed({"type": "error", "error": {"message": "Cancelled a request for input"}})
    parser.feed({"type": "step_finish", "part": {"tokens": {"input": 1}}})
    assert parser.error is None
    parser.feed({"type": "error", "error": {"message": "context overflow"}})
    assert parser.error == "context overflow"


def test_claude_usage_text_and_reset_times():
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from tokenia.quota import parse_claude_usage

    tz = ZoneInfo("America/Los_Angeles")
    now = datetime(2026, 12, 7, 9, 0, tzinfo=tz).timestamp()
    text = ("Current session: 25% used · resets 11:30am (America/Los_Angeles)\n"
            "Current week (all models): 4% used · day 6 of 7 · resets Dec 12, 2pm (America/Los_Angeles)\n"
            "Current week (Sonnet 5.5): 1% used · resets Jan 2, 9am (America/Los_Angeles)\n"
            "Current week (odd): 3% used · resets someday (America/Los_Angeles)\n")
    session, week, sonnet, odd = parse_claude_usage(text, now)
    assert session["name"] == "5h" and session["budget_left_pct"] == 75 and session["time_left_pct"] == 50
    assert session["resets_at"] == datetime(2026, 12, 7, 11, 30, tzinfo=tz).timestamp()
    assert week["name"] == "week" and week["resets_at"] == datetime(2026, 12, 12, 14, tzinfo=tz).timestamp()
    assert sonnet["name"] == "week_sonnet_5_5" and sonnet["resets_at"] == datetime(2027, 1, 2, 9, tzinfo=tz).timestamp()
    assert odd["resets_at"] is None and odd["time_left_pct"] is None and odd["budget_left_pct"] == 97


def test_slots_go_by_priority_then_arrival():
    import asyncio

    from tokenia.runs import Slots

    async def main():
        slots, order = Slots(1), []
        await slots.acquire("normal")  # the one slot is taken

        async def wait(name, priority):
            await slots.acquire(priority)
            order.append(name)

        tasks = {}
        for name, priority in (("low", "low"), ("normal", "normal"), ("high1", "high"), ("gone", "high"), ("high2", "high")):
            tasks[name] = asyncio.create_task(wait(name, priority))
            await asyncio.sleep(0)
        tasks["gone"].cancel()  # a cancelled waiter is skipped
        await asyncio.sleep(0)
        for _ in range(4):
            slots.release()
            await asyncio.sleep(0)
            await asyncio.sleep(0)
        assert order == ["high1", "high2", "normal", "low"]

        # A waiter cancelled just as it is handed the slot passes it on.
        late = asyncio.create_task(wait("late", "normal"))
        after = asyncio.create_task(wait("after", "low"))  # gets the slot the cancelled waiter passes on
        await asyncio.sleep(0)
        slots.release()
        late.cancel()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert order[-1] == "after" and slots.free == 0
        await after
        slots.release()
        assert slots.free == 1

    asyncio.run(main())


def test_cursor_answer_only_in_the_result_is_kept():
    parser = VENDORS["cursor"].parser(spec("cursor"))
    assert parser.feed({"type": "assistant", "message": {"content": [{"type": "text", "text": "full"}]}}) == []
    assert parser.feed({"type": "result", "subtype": "success", "result": "MANGO"}) == ["MANGO"]
    streamed = VENDORS["cursor"].parser(spec("cursor"))
    assert streamed.feed({"type": "assistant", "timestamp_ms": 1, "message": {"content": [{"type": "text", "text": "M"}]}}) == ["M"]
    assert streamed.feed({"type": "result", "subtype": "success", "result": "M"}) == []  # not twice


def test_opencode_compacts_on_the_larger_model_before_switching_down(tmp_path, monkeypatch):
    import asyncio

    from tokenia.agents.base import Usage
    from tokenia.config import load_config

    from conftest import home_setup

    config = load_config(home_setup(tmp_path / "cfg"))  # chat-flash: 256k window; chat-local: 64k, 16k replies
    oc = VENDORS["opencode"]
    history: list = []
    compacted: list = []

    async def messages(spec, executable, env):
        return history

    async def compact(spec, executable, env, model):
        compacted.append(model)
        return Usage(input_tokens=200_000, output_tokens=900)

    monkeypatch.setattr(oc, "messages", messages)
    monkeypatch.setattr(oc, "compact", compact)

    def turn(model, **changes):
        values = {"model": model, "resume_id": "ses_x", **changes}
        return asyncio.run(oc.before_turn(spec("opencode", **values), "opencode", {}, config))

    def step(model, tokens):
        return {"type": "assistant", "model": {"id": model}, "tokens": {"input": 100, "output": 10,
                                                                          "cache": {"read": tokens - 110, "write": 0}}}

    history[:] = [step("chat-flash", 200_000)]
    spent = turn("chat-local")
    assert compacted == ["chat-flash"] and spent.input_tokens == 200_000
    compacted.clear()
    assert turn("chat-flash") is None and turn("chat-pro") is None  # the same or a larger window
    history[:] = [step("chat-flash", 40_000)]
    assert turn("chat-local") is None  # it fits the 64k window: nothing is summarized yet
    history[:] = [step("chat-flash", 50_000)]
    assert turn("chat-local") is not None  # past the window less its replies (48k)
    history[:] = [step("chat-flash", 200_000), {"type": "compaction", "status": "completed"}]
    assert turn("chat-local") is None  # just compacted
    history[:] = [step("chat-flash", 200_000)]
    assert turn("chat-local", interactive=True) is None and turn("chat-local", resume_id=None) is None
    assert compacted == ["chat-flash"]

    async def broken(spec, executable, env, model):
        raise RuntimeError("no server")

    monkeypatch.setattr(oc, "compact", broken)
    assert turn("chat-local") is None  # the turn goes on; OpenCode compacts on the new model itself


def test_reading_each_clis_history(tmp_path, monkeypatch):
    """What someone typed and the agent's final reply, from each CLI's own files (formats as the
    CLIs write them: Claude Code, Codex, Cursor and OpenCode)."""
    import asyncio

    from tokenia.agents.codex import OPENING

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / ".codex"))

    def write(path, entries):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(e) + "\n" for e in entries))

    def history(vendor, native, home=None):
        return asyncio.run(VENDORS[vendor].history(native, vendor, str(tmp_path), home)).last(10)

    write(tmp_path / ".claude/projects/-ws/c1.jsonl", [
        {"type": "queue-operation"},
        {"type": "user", "timestamp": "2026-12-14T06:24:45.644Z", "message": {"role": "user", "content": "Remember MANGO."}},
        {"type": "assistant", "message": {"id": "m1", "role": "assistant", "content": [{"type": "text", "text": "ok"}]}},
        {"type": "user", "isMeta": True, "message": {"role": "user", "content": "<local-command-caveat>…"}},
        {"type": "user", "message": {"role": "user", "content": "<command-name>/model</command-name>"}},
        {"type": "user", "isCompactSummary": True, "isVisibleInTranscriptOnly": True,
         "message": {"role": "user", "content": "This session is being continued from a previous conversation…"}},
        {"type": "user", "message": {"role": "user", "content": "<local-command-stdout>Compacted </local-command-stdout>"}},
        {"type": "user", "timestamp": "2026-12-14T06:25:00Z", "message": {"role": "user", "content": [{"type": "text", "text": "Read note.txt."}]}},
        {"type": "assistant", "message": {"id": "m2", "role": "assistant", "content": [{"type": "text", "text": "Let me look."}]}},
        {"type": "assistant", "message": {"id": "m2", "role": "assistant", "content": [{"type": "tool_use", "input": {}}]}},
        {"type": "user", "toolUseResult": {}, "message": {"role": "user", "content": [{"type": "tool_result", "content": "hello"}]}},
        {"type": "assistant", "isSidechain": True, "message": {"id": "s", "content": [{"type": "text", "text": "a sub-agent"}]}},
        {"type": "assistant", "message": {"id": "m3", "role": "assistant", "content": [{"type": "text", "text": "It says "}]}},
        {"type": "assistant", "message": {"id": "m3", "role": "assistant", "content": [{"type": "text", "text": "hello."}]}},
        {"type": "user", "timestamp": "2026-12-14T06:26:00Z", "message": {"role": "user", "content": "And now?"}},
    ])
    assert history("claude", "c1") == [
        {"user": "Remember MANGO.", "assistant": "ok", "at": 1797229485},
        {"user": "Read note.txt.", "assistant": "It says hello.", "at": 1797229500},
        {"user": "And now?", "assistant": None, "at": 1797229560},  # cut off before a reply
    ]

    def message(role, text, kind=None, phase=None, at="2026-12-14T06:24:48.833Z"):
        kind = kind or ("output_text" if role == "assistant" else "input_text")
        return {"timestamp": at, "type": "response_item",
                "payload": {"type": "message", "role": role, "phase": phase, "content": [{"type": kind, "text": text}]}}

    write(tmp_path / ".codex/sessions/2026/12/14/rollout-2026-12-14T06-24-48-x1.jsonl", [
        {"type": "session_meta", "payload": {"cwd": "/ws"}},
        message("developer", "You are Codex"),
        message("user", "<environment_context>\n  <cwd>/ws</cwd>"),
        message("user", OPENING), message("assistant", "ok", phase="final_answer"),
        message("user", "[Instructions]\nBe brief.\n\n[Request]\nRun cat note.txt."),
        message("assistant", "I'll read it.", phase="commentary"),
        {"type": "response_item", "payload": {"type": "custom_tool_call"}},
        message("assistant", "`note.txt` says hello.", phase="final_answer"),
        {"type": "event_msg", "payload": {"type": "task_complete", "last_agent_message": "`note.txt` says hello."}},
    ])
    assert history("codex", "x1") == [{"user": "Run cat note.txt.", "assistant": "`note.txt` says hello.", "at": 1797229488}]

    write(tmp_path / ".cursor/projects/old/agent-transcripts/k1/k1.jsonl", [
        {"role": "user", "message": {"content": [{"type": "text", "text": "<user_query>\nolder copy\n</user_query>"}]}}])
    newest = tmp_path / ".cursor/projects/ws/agent-transcripts/k1/k1.jsonl"
    write(newest, [
        {"role": "user", "message": {"content": [{"type": "text", "text":
            "<timestamp>Sunday, Dec 13, 2026, 10:25 PM (UTC-8)</timestamp>\n<user_query>\n[Instructions]\nBe brief.\n\n"
            "[Request]\nRead note.txt.\n</user_query>"}]}},
        {"role": "assistant", "message": {"content": [{"type": "tool_use", "input": {}}]}},
        {"role": "assistant", "message": {"content": [{"type": "text", "text": "It holds hello."}]}},
        {"type": "turn_ended", "status": "success"},
    ])
    os.utime(newest, (2_000_000_000, 2_000_000_000))
    assert history("cursor", "k1") == [{"user": "Read note.txt.", "assistant": "It holds hello.", "at": 1797229500}]

    oc = VENDORS["opencode"]

    async def messages(spec, executable, env):
        assert spec.resume_id == "ses_1" and env["XDG_DATA_HOME"] == str(tmp_path / "home" / "data")
        return [{"type": "user", "text": "Read note.txt.", "time": {"created": 1797229553902}},
                {"type": "assistant", "content": [{"type": "tool", "name": "read"}]},
                {"type": "assistant", "content": [{"type": "text", "text": "It is hello."}]},
                {"type": "compaction", "summary": "…"}, {"type": "idle"}]

    monkeypatch.setattr(oc, "messages", messages)
    (tmp_path / "home").mkdir()
    assert history("opencode", "ses_1", tmp_path / "home") == [{"user": "Read note.txt.", "assistant": "It is hello.", "at": 1797229553}]
    assert history("claude", "missing") == [] and history("opencode", "ses_1", tmp_path / "nowhere") == []


def test_claude_activity_from_a_real_run():
    """Claude's tool calls, its task list and a background command, from a real run."""
    parser = VENDORS["claude"].parser(spec("claude"))
    out = []
    for line in (FIXTURES / "claude_activity.jsonl").read_text().splitlines():
        out += [p for p in parser.feed(json.loads(line)) if isinstance(p, dict)]
    steps = [(p["kind"], p["status"], p["summary"]) for p in out if p["type"] == "agent_activity" and p["kind"] != "plan"]
    assert steps[:6] == [
        ("read", "in_progress", "/ws/note.txt"), ("read", "completed", "/ws/note.txt"),
        ("edit", "in_progress", "/ws/note.txt"), ("edit", "completed", "/ws/note.txt"),
        ("command", "in_progress", "ls missing_file"), ("command", "failed", "ls missing_file"),
    ]
    # The background command ends with its task, after the first reply, not with "running in background".
    kinds = [p["type"] if p["type"] == "part" else (p["kind"], p["status"]) for p in out if p.get("kind") != "plan"]
    assert kinds.index(("command", "completed")) > kinds.index("part")
    plans = [p for p in out if p.get("kind") == "plan"]
    assert plans[-1]["summary"] == "4 of 4 done" and len(plans[-1]["steps"]) == 4
    assert plans[3]["steps"][0] == {"text": "Read note.txt", "status": "pending"}
    assert len({p["id"] for p in plans}) == len(plans)  # each version of the plan is its own item
    assert all(len(p["summary"]) <= 200 and "\n" not in p["summary"] for p in out if p["type"] == "agent_activity")
    assert kinds.count("part") == 2 and parser.running == {}


def test_claude_subagents_and_unfinished_background_work():
    parser = VENDORS["claude"].parser(spec("claude"))
    out = []
    for event in [
        {"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "a1", "name": "Agent",
                                                         "input": {"description": "review the diff"}}]}},
        {"type": "system", "subtype": "task_started", "task_id": "k1", "tool_use_id": "a1", "task_type": "local_agent"},
        {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "a1", "content": "launched"}]}},
        {"type": "assistant", "parent_tool_use_id": "a1", "message": {"content": [
            {"type": "text", "text": "a sub-agent's words"},
            {"type": "tool_use", "id": "s1", "name": "mcp__chat__post", "input": {"text": "hi"}}]}},
        {"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "main"}}},
    ]:
        out += parser.feed(event)
    assert out[0]["kind"] == "subagent" and out[0]["summary"] == "review the diff"
    assert out[1] == {**out[0], "id": "act_s1", "kind": "mcp", "summary": "chat.post", "parent": "act_a1"}
    assert out[2:] == ["main"]  # a sub-agent's text is not the reply
    assert parser.running == {"k1": {"kind": "subagent", "summary": "review the diff"}}
    done = parser.feed({"type": "system", "subtype": "task_notification", "task_id": "k1", "tool_use_id": "a1",
                        "status": "failed"})
    assert done[0]["status"] == "failed" and parser.running == {}


def test_a_multi_line_command_on_one_line():
    parser = VENDORS["codex"].parser(spec("codex"))
    item = parser.feed({"method": "item/started", "params": {"item": {
        "id": "i1", "type": "commandExecution", "command": "/bin/bash -lc 'ls\nls missing_file\n'"}}})
    assert item[0]["summary"] == "ls; ls missing_file"


def test_a_codex_compaction_is_a_turn_on_the_app_server():
    parser = VENDORS["codex"].parser(spec("codex", resume_id="t1", compact=True))
    parser.feed({"id": 2, "result": {"thread": {"id": "t1"}}})
    assert json.loads(parser.outbox.pop()) == {"jsonrpc": "2.0", "id": 3, "method": "thread/compact/start",
                                               "params": {"threadId": "t1"}}
    parser.feed({"method": "thread/tokenUsage/updated", "params": {"tokenUsage": {
        "last": {"inputTokens": 180000, "totalTokens": 181000}, "modelContextWindow": 258400}}})
    assert parser.context is None and parser.usage.input_tokens == 180000  # spent, but not the new size
    parser.feed({"method": "item/completed", "params": {"item": {"type": "contextCompaction", "id": "c1"}}})
    assert parser.takes_input  # not over until the thread is idle (no turn of its own was named)
    parser.feed({"method": "thread/status/changed", "params": {"status": {"type": "idle"}}})
    assert not parser.takes_input and parser.error is None


def test_a_codex_turn_waits_for_its_end_after_compacting_on_its_own():
    parser = VENDORS["codex"].parser(spec("codex", resume_id="t1"))
    parser.feed({"id": 2, "result": {"thread": {"id": "t1"}}})
    parser.feed({"method": "turn/started", "params": {"turn": {"id": "tu1"}}})
    parser.feed({"method": "item/completed", "params": {"item": {"type": "contextCompaction", "id": "c1"}}})
    parser.feed({"method": "thread/status/changed", "params": {"status": {"type": "idle"}}})  # comes before turn/completed
    assert parser.takes_input
    parser.feed({"method": "turn/completed", "params": {"turn": {"id": "tu1", "status": "failed", "error": {"message": "boom"}}}})
    assert not parser.takes_input and parser.error == "boom"
    assert VENDORS["codex"].parser(spec("codex")).feed({"method": "item/started", "params": {"item": {
        "id": "w1", "type": "webSearch", "query": ""}}})[0]["summary"] == "web search"


def test_claude_context_follows_the_main_agent_and_compaction():
    parser = VENDORS["claude"].parser(spec("claude"))
    events = [
        {"type": "assistant", "parent_tool_use_id": None, "message": {"model": "claude-opus-9", "content": [],
         "usage": {"input_tokens": 1, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 50000, "output_tokens": 9}}},
        {"type": "system", "subtype": "compact_boundary", "compact_metadata": {"pre_tokens": 150000, "post_tokens": 4000}},
        {"type": "assistant", "parent_tool_use_id": "toolu_1", "message": {"model": "claude-haiku-9", "content": [],
         "usage": {"input_tokens": 70000}}},
        {"type": "result", "subtype": "success", "usage": {},
         "modelUsage": {"claude-haiku-9": {"contextWindow": 1000000}, "claude-opus-9": {"contextWindow": 200000}}},
    ]
    for event in events:
        parser.feed(event)
    # Compacted on its own mid-turn, with no call since: the size Claude gave for after it.
    assert parser.context == {"tokens": 4000, "window": 200000}

    parser = VENDORS["claude"].parser(spec("claude"))
    for event in events[:1] + events[2:]:
        parser.feed(event)
    assert parser.context == {"tokens": 50110, "window": 200000}


def test_codex_context_from_its_rollout(tmp_path):
    from tokenia.agents.codex_files import last_context

    def count(total):
        return {"type": "event_msg", "payload": {"type": "token_count", "info": {
            "last_token_usage": {"input_tokens": total - 1, "output_tokens": 1, "total_tokens": total},
            "model_context_window": 258400}}}

    path = tmp_path / "rollout.jsonl"
    lines = [{"type": "event_msg", "payload": {"type": "token_count", "info": None}}, count(5000), count(8000)]
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    assert last_context(path) == {"tokens": 8000, "window": 258400}
    with path.open("a") as file:  # compacted, not counted again yet: size unknown, window known
        file.write(json.dumps({"type": "compacted", "payload": {}}) + "\n")
    assert last_context(path) == {"tokens": None, "window": 258400}


def test_codex_app_server_turn_events():
    spec = RunSpec(vendor="codex", model="gpt-6-luna", effort="low", prompt="go", workspace="/ws", scope=["/x"],
                   instructions=None, extra_access="none", resume_id=None, timeout=60)
    parser = VENDORS["codex"].parser(spec)
    assert parser.feed({"id": 2, "result": {"thread": {"id": "th1"}}}) == [] and parser.session_id == "th1"
    turn = json.loads(parser.outbox.pop())
    assert turn["method"] == "turn/start" and turn["params"]["sandboxPolicy"] == {"type": "workspaceWrite", "writableRoots": ["/x"]}
    assert not parser.ready
    parser.feed({"id": 3, "result": {"turn": {"id": "tu1"}}})
    assert parser.ready and json.loads(parser.input_line("stop"))["params"]["expectedTurnId"] == "tu1"
    # Codex asks something no one can answer: refused, so it doesn't wait.
    parser.feed({"id": 99, "method": "item/commandExecution/requestApproval", "params": {}})
    assert json.loads(parser.outbox.pop())["error"]["code"] == -32601
    plan = parser.feed({"method": "turn/plan/updated", "params": {"plan": [{"step": "a", "status": "completed"},
                                                                          {"step": "b", "status": "inProgress"}]}})
    assert plan[0]["summary"] == "1 of 2 done; now: b"
    parser.feed({"method": "error", "params": {"willRetry": False, "error": {
        "message": "You've hit your usage limit.", "codexErrorInfo": "usageLimitExceeded"}}})
    assert parser.limit == {} and parser.error and not parser.takes_input


def test_an_inbox_keeps_order_and_counts_what_was_lost():
    import asyncio
    from tokenia.agents import Inbox

    async def scenario():
        inbox, got = Inbox(), []

        async def deliver(text):
            await asyncio.sleep(0.01)
            got.append(text)
            return text != "refused"

        assert await inbox.send("a") == "held" and await inbox.send("b") == "held"
        starting = asyncio.create_task(inbox.start(deliver))
        await asyncio.sleep(0)
        assert await inbox.send("c") == "sent"  # waits for a and b to go in first
        await starting
        assert got == ["a", "b", "c"]
        assert await inbox.send("refused") == "failed"
        inbox.close()
        assert await inbox.send("d") == "closed"

        never = Inbox()  # the turn failed before its CLI was up
        await never.send("x")
        never.close()
        return never.lost

    assert asyncio.run(scenario()) == 1


def activity_of(vendor: str, fixture: str):
    parser = VENDORS[vendor].parser(spec(vendor))
    text, steps = [], []
    for line in (FIXTURES / fixture).read_text().splitlines():
        for piece in parser.feed(json.loads(line)):
            (text if isinstance(piece, str) else steps).append(piece)
    return parser, "".join(text), steps


def test_cursor_activity_from_a_real_run():
    parser, text, steps = activity_of("cursor", "cursor_activity.jsonl")
    assert text == "world" and parser.usage.input_tokens > 0
    plans = [s for s in steps if s["kind"] == "plan"]
    assert plans[0]["summary"] == "0 of 4 done; now: Read seed.txt" and plans[-1]["summary"] == "4 of 4 done"
    done = {(s["kind"], s["summary"]): s["status"] for s in steps if s["kind"] != "plan"}
    assert done == {("read", "/ws/seed.txt"): "completed", ("edit", "/ws/note.txt"): "completed",
                    ("read", "hello in /ws"): "completed", ("command", "ls missing_file"): "failed"}
    ids = {s["id"] for s in steps if s["kind"] != "plan"}
    assert len(ids) == 4 and all("\n" not in i for i in ids)  # one item per call, started then ended


def test_opencode_activity_from_a_real_run():
    parser, text, steps = activity_of("opencode", "opencode_activity.jsonl")
    assert text.strip() == "world"
    assert steps[0]["kind"] == "plan" and steps[0]["summary"] == "0 of 5 done"
    assert [(s["kind"], s["summary"], s["status"]) for s in steps[1:]] == [
        ("read", "seed.txt", "completed"), ("edit", "note.txt", "completed"), ("read", "hello in .", "completed"),
        ("command", "ls missing_file", "failed")]


def test_tool_tables():
    from tokenia.agents.base import tool_step
    table = {"Grep": ("read", "pattern in path"), "Task": ("subagent", "description|kind"), "Sh": ("command", "command")}
    assert tool_step(table, "Grep", {"pattern": "x"}) == ("read", "x")
    assert tool_step(table, "Task", {"kind": "explore"}) == ("subagent", "explore")
    assert tool_step(table, "Sh", {"command": "a\nb"}) == ("command", "a; b")
    assert tool_step(table, "Nope", {}) == ("other", "Nope") and tool_step(table, "Task", {}) == ("subagent", "Task")
