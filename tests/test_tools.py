"""mcp.toml: Tokenia's own tool groups at /mcp/<group>, the user's servers, and which runs get them."""

from __future__ import annotations

import base64
import json
from dataclasses import replace

import httpx
import pytest
from fastapi.testclient import TestClient

from tokenia.app import create_app
from tokenia.config import load_config, load_tools

from conftest import home_setup

SEARX = "http://searx.example"
MCP_HEADERS = {"accept": "application/json, text/event-stream", "content-type": "application/json"}
VENDORS, MODELS = {"claude", "codex", "cursor", "opencode"}, {"claude", "opencode-local"}


def tools_from(tmp_path, text):
    (tmp_path / "mcp.toml").write_text(text)
    return load_tools(tmp_path / "mcp.toml", VENDORS, MODELS, load_config(home_setup(tmp_path / "svc")).services)


def test_mcp_toml(tmp_path):
    assert load_tools(tmp_path / "none.toml", VENDORS, MODELS).builtin == ()
    tools = tools_from(tmp_path, f'[builtin.search]\nsearxng = "{SEARX}/"\n[servers.kb]\nurl = "http://kb/mcp"\n'
                                 'headers = { A = "b" }\n[attach]\ndefault = ["kb"]\nopencode = ["search", "kb"]\n'
                                 'claude = []\n')
    assert tools.search.searxng == SEARX and tools.builtin == ("search",)
    assert tools.exclusive == frozenset()
    assert tools_from(tmp_path, '[servers.tg]\nurl = "x"\nexclusive = true\n').exclusive == {"tg"}
    assert tools.for_run("opencode-local", "opencode") == ("search", "kb")
    assert tools.for_run("claude", "claude") == () and tools.for_run("codex", "codex") == ("kb",)
    # A group that is off (no SearXNG set) drops out of attach.
    assert tools_from(tmp_path, '[attach]\nopencode = ["search"]\n').for_run("x", "opencode") == ()
    for bad, message in (('[builtin.paint]\n', "unknown built-in group paint"),
                         ('[attach]\nopencode = ["nope"]\n', "no tool server nope"),
                         ('[attach]\nfriday = []\n', "attach.friday"),
                         ('[servers.kb]\nheaders = {}\n', "servers.kb needs a url"),
                         ('[servers.search]\nurl = "x"\n', "built-in group's name"),
                         ('[servers.kb]\nurl = "x"\nheaders = "A: b"\n', "kb.headers must be a table"),
                         ('[servers.kb]\nurl = "x"\ntimeout = "60"\n', "kb.timeout must be a positive number"),
                         ('[servers.tg]\nurl = "x"\nexclusive = "yes"\n', "tg.exclusive must be true or false"),
                         ('[servers.tg]\nurl = "x"\nexclusive = true\n[attach]\ndefault = ["tg"]\n',
                          "attach.default: tg is exclusive"),
                         ('[builtin.search]\nsearxng = "x"\nresult = 3\n', "builtin.search.result")):
        with pytest.raises(ValueError, match=message):
            tools_from(tmp_path, bad)


PNG = b"\x89PNG\r\n\x1a\nfake"
SENT: list[httpx.Request] = []


def searxng(request: httpx.Request) -> httpx.Response:
    """SearXNG, and the local image server."""
    SENT.append(request)
    if str(request.url).startswith("http://127.0.0.1:9910/v1/images/"):
        is_json = request.headers["content-type"].startswith("application/json")
        n = int(json.loads(request.content).get("n", 1)) if is_json else 1
        return httpx.Response(200, json={"created": 1, "model": "qwen-image-2.1", "seed": 7, "size": "1024x1024",
                                         "output_format": "png", "data": [{"b64_json": base64.b64encode(PNG).decode()}] * n})
    if not str(request.url).startswith(SEARX + "/search?"):
        return httpx.Response(404)
    return httpx.Response(200, json={"results": [{"title": "FastAPI", "url": "https://fastapi.tiangolo.com",
                                                  "content": "lifespan events", "engines": ["bing"]}]})


@pytest.fixture
def hub(env, tmp_path):
    tools = tools_from(tmp_path, f'[builtin.search]\nsearxng = "{SEARX}"\n[builtin.image]\nmodels = ["image-local", "image-remote"]\n[servers.kb]\nurl = "http://kb/mcp"\n'
                                 'headers = { Authorization = "Bearer kb_secret" }\n'
                                 '[attach]\nopencode = ["search"]\nclaude = ["kb", "search"]\n')
    config = replace(env.config, root=tmp_path / "hub-data", tools=tools)
    with TestClient(create_app(config, transport=httpx.MockTransport(searxng)), client=("127.0.0.1", 50001)) as client:
        env.hub, env.hub_config = client, config
        yield env


def test_search_group_is_an_mcp_server(hub):
    c = hub.hub
    call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "web_search", "arguments": {"query": "fastapi lifespan"}}}
    r = c.post("/mcp/search", headers=MCP_HEADERS, json=call)
    assert r.status_code == 200, r.text
    result = r.json()["result"]
    assert result["content"][0]["text"] == "1. FastAPI\n   https://fastapi.tiangolo.com\n   lifespan events\n   (bing)"
    assert "structuredContent" not in result
    listed = c.get("/v1/tools").json()
    assert [(d["name"], d["builtin"], d["url"]) for d in listed["data"]] == [
        ("search", True, "http://testserver/mcp/search"), ("image", True, "http://testserver/mcp/image"),
        ("kb", False, "http://kb/mcp")]
    assert [t["name"] for t in listed["data"][1]["tools"]] == ["generate_image", "edit_image", "list_loras"]
    assert listed["data"][0]["tools"][0]["description"].startswith("Search the web.")
    assert listed["attach"] == {"opencode": ["search"], "claude": ["kb", "search"]}
    assert listed["defaults"]["claude"] == ["kb", "search"] and listed["defaults"]["codex"] == []
    assert listed["defaults"]["cursor"] == []
    models = {m["id"]: m for m in c.get("/v1/models").json()["data"]}
    assert models["opencode-local"]["tools"] == ["search"]
    assert "/mcp/search" in c.get("/help.md").text
    assert c.post("/mcp/paint", headers=MCP_HEADERS, json=call).status_code == 404


def test_attached_servers_reach_the_runs(hub):
    c = hub.hub
    port = hub.hub_config.port
    session = c.post("/v1/sessions", json={"vendor": "opencode", "name": "oc", "workspace": str(hub.workspace)}).json()
    assert session["mcp_servers"] == {}  # attached at run time, not stored with the session
    assert c.post("/v1/responses", json={"model": "opencode-local", "conversation": "oc", "input": "hi"}).json()["status"] == "completed"
    home = hub.hub_config.root / "agents" / session["id"].replace(":", "_")
    settings = json.loads((home / "config/opencode/opencode.json").read_text())
    search = settings["mcp"]["search"]
    assert list(settings["mcp"]) == ["search"] and search["url"] == f"http://127.0.0.1:{port}/mcp/search"
    assert list(search["headers"]) == ["X-Tokenia-Run"]  # how the tools know the run's workspace
    assert c.app.state.hub.runs == {}  # forgotten when the run ended
    assert settings["websearch"] is False

    # Claude: both, and a session's own server of the same name wins.
    own = {"kb": {"url": "http://other/mcp", "headers": {}}}
    c.post("/v1/sessions", json={"vendor": "claude", "name": "cl", "workspace": str(hub.workspace), "mcp_servers": own})
    assert c.post("/v1/responses", json={"model": "claude", "conversation": "cl", "input": "hi"}).json()["status"] == "completed"
    servers = hub.calls()[-1]["mcp_config"]["mcpServers"]
    assert servers["kb"]["url"] == "http://other/mcp"
    assert servers["search"]["url"] == f"http://127.0.0.1:{port}/mcp/search"

    # Codex: nothing attached.
    assert c.post("/v1/chat/completions", json={"model": "codex", "messages": [{"role": "user", "content": "hi"}]}).status_code == 200
    assert "mcp_servers." not in " ".join(hub.calls()[-1]["argv"])
    for log in (hub.hub_config.root / "log").glob("*"):
        assert "kb_secret" not in log.read_text() and "fastapi lifespan" not in log.read_text()


def mcp_call(client, group, tool, arguments, headers=None):
    r = client.post(f"/mcp/{group}", headers={**MCP_HEADERS, **(headers or {})},
                    json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": arguments}})
    assert r.status_code == 200, r.text
    return r.json()["result"]


def test_image_group_saves_into_the_runs_workspace(hub):
    c, ws = hub.hub, hub.workspace
    c.app.state.hub.runs["run-token"] = {"workspace": str(ws), "scope": []}
    token = {"X-Tokenia-Run": "run-token"}
    result = mcp_call(c, "image", "generate_image", {"prompt": "A red fox, in snow!", "n": 2, "loras": ["ink:0.8"]}, token)
    assert result["content"][0]["text"] == ("Saved media/a-red-fox-in-snow.png, media/a-red-fox-in-snow-2.png "
                                            "(image-local, 1024x1024, seed 7)")
    assert (ws / "media" / "a-red-fox-in-snow.png").read_bytes() == PNG
    sent = json.loads(SENT[-1].content)
    assert sent["model"] == "qwen-image-2.1" and sent["loras"] == ["ink:0.8"] and sent["n"] == 2

    (ws / "in.png").write_bytes(PNG)
    result = mcp_call(c, "image", "edit_image", {"prompt": "add a hat", "images": ["in.png"], "mask": "in.png",
                                                 "folder": "out/x", "name": "hat", "steps": 20}, token)
    assert result["content"][0]["text"].startswith("Saved out/x/hat.png")
    body = SENT[-1].content
    assert b'name="mask"' in body and b'name="steps"\r\n\r\n20' in body and body.count(PNG) == 2

    for bad, message in (({"images": ["../secret.png"]}, "outside this run's workspace"),
                         ({"images": ["in.png"], "folder": "/etc"}, "outside this run's workspace"),
                         ({"images": ["in.png"], "model": "image-remote"}, "no image model 'image-remote'")):
        result = mcp_call(c, "image", "edit_image", {"prompt": "x", **bad}, token)
        assert result["isError"] and message in result["content"][0]["text"], result

    # No run (an outside client): the image inline, nothing written.
    result = mcp_call(c, "image", "generate_image", {"prompt": "a fox"})
    assert result["content"][1] == {"type": "image", "data": base64.b64encode(PNG).decode(), "mimeType": "image/png"}
    assert sorted(p.name for p in (ws / "media").iterdir()) == ["a-red-fox-in-snow-2.png", "a-red-fox-in-snow.png"]


def test_a_session_or_call_picks_its_own_tools(hub):
    c, port = hub.hub, hub.hub_config.port

    def servers():
        return hub.calls()[-1].get("mcp_config", {}).get("mcpServers", {})

    made = c.post("/v1/sessions", json={"vendor": "claude", "name": "pick", "workspace": str(hub.workspace),
                                        "tools": ["image"]})
    assert made.status_code == 201 and made.json()["tools"] == ["image"]
    c.post("/v1/responses", json={"model": "claude", "conversation": "pick", "input": "hi"})
    assert list(servers()) == ["image"] and servers()["image"]["url"] == f"http://127.0.0.1:{port}/mcp/image"

    assert c.patch("/v1/sessions/pick", json={"tools": []}).json()["tools"] == []
    c.post("/v1/responses", json={"model": "claude", "conversation": "pick", "input": "hi"})
    assert "--mcp-config" not in hub.calls()[-1]["argv"]  # none at all

    assert c.patch("/v1/sessions/pick", json={"tools": None}).json()["tools"] is None  # back to [attach]
    c.post("/v1/responses", json={"model": "claude", "conversation": "pick", "input": "hi"})
    assert sorted(servers()) == ["kb", "search"]

    # A headless call, and the errors.
    c.post("/v1/chat/completions", json={"model": "codex", "tools": ["search"],
                                         "messages": [{"role": "user", "content": "hi"}]})
    assert f'mcp_servers.search.url="http://127.0.0.1:{port}/mcp/search"' in " ".join(hub.calls()[-1]["argv"])
    assert "mcp_servers.search.tool_timeout_sec=600" in hub.calls()[-1]["argv"]  # not Codex's 60 s
    bad = c.post("/v1/sessions", json={"vendor": "claude", "workspace": str(hub.workspace), "tools": ["nope"]})
    assert bad.status_code == 400 and "no tool server nope" in bad.json()["error"]["message"]
    bad = c.post("/v1/sessions", json={"vendor": "cursor", "workspace": str(hub.workspace), "tools": ["image"]})
    assert bad.status_code == 400 and bad.json()["error"]["param"] == "tools"


ALPHA, ADAPTER, MP3, MP4 = "https://alpha.example/v1", "http://adapter.example/v1", b"ID3fake-mp3", b"fake-mp4"


@pytest.fixture
def media(tmp_path):
    """Tokenia with a chat provider and a media one in OpenAI format (fakes), the audio, vision
    and video groups on, no agents."""
    (tmp_path / "providers").mkdir()
    (tmp_path / "providers" / "alpha.toml").write_text(f'base_url = "{ALPHA}"\napi_key = "k"\n'
                                                          '[models.chat-free]\nmodel = "chat-model"\n')
    (tmp_path / "providers" / "media.toml").write_text(f'base_url = "{ADAPTER}"\n'
                                                       '[models.audio-remote]\ntype = "audio"\nmodel = "audio-model"\n'
                                                       '[models.video-remote]\ntype = "video"\nmodel = "video-model"\n')
    (tmp_path / "mcp.toml").write_text('[builtin.audio]\nmodels = ["audio-remote"]\n[builtin.vision]\nmodels = ["chat-free"]\n'
                                       '[builtin.video]\nmodels = ["video-remote"]\n[attach]\nopencode = ["vision"]\n')
    config = load_config(tmp_path / "config.toml")
    config = replace(config, root=tmp_path / "data", models={})
    sent = []

    def provider(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        path = request.url.path
        if str(request.url) == ADAPTER + "/audio/speech":
            return httpx.Response(200, content=MP3, headers={"content-type": "audio/mpeg", "x-audio-duration": "2.5"})
        if str(request.url) == ADAPTER + "/videos":
            return httpx.Response(200, json={"id": "cgt-1", "object": "video", "model": "video-model", "status": "queued",
                                             "seconds": "5", "ratio": "16:9", "resolution": "720p"})
        if path.endswith("/content"):
            if request.url.params.get("variant") == "last_frame":
                return httpx.Response(200, content=PNG, headers={"content-type": "image/png"})
            return httpx.Response(200, content=MP4, headers={"content-type": "video/mp4"})
        if str(request.url).startswith(ADAPTER + "/videos/cgt-"):
            if request.method == "DELETE":
                return httpx.Response(200, json={"id": "cgt-1", "object": "video.deleted", "deleted": True})
            done = len([r for r in sent if r.url.path.endswith("/videos/cgt-1")]) > 2  # the third check finds it done
            failed = path.endswith("cgt-2")
            return httpx.Response(200, json={"id": "cgt-1", "object": "video", "model": "video-model", "created_at": 1,
                                             "seconds": "5", "ratio": "16:9", "resolution": "720p", "seed": 3,
                                             "status": "failed" if failed else "completed" if done else "in_progress",
                                             "error": {"code": "failed", "message": "sensitive content"} if failed else None})
        if str(request.url) == ALPHA + "/chat/completions":
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": " A red fox. "}}]})
        return httpx.Response(404)

    ws = tmp_path / "ws"
    ws.mkdir()
    with TestClient(create_app(config, transport=httpx.MockTransport(provider)), client=("127.0.0.1", 2)) as client:
        client.app.state.hub.runs["t"] = {"workspace": str(ws), "scope": []}
        client.sent, client.ws = sent, ws
        yield client


def test_load_tools_media_groups(tmp_path):
    (tmp_path / "providers").mkdir()
    (tmp_path / "providers" / "local-images.toml").write_text('base_url = "http://127.0.0.1:9910/v1"\n'
                                                      '[models.image-local]\ntype = "image"\nmodel = "q"\n')
    services = load_config(tmp_path / "none.toml").services  # no audio-remote, no chat-free
    tools = tools_from(tmp_path, "[builtin.audio]\nmodels = ['audio-remote']\n[builtin.vision]\nmodels = ['chat-free']\n")
    assert tools.audio is None and tools.vision is None
    with pytest.raises(ValueError, match="image-local is not a chat model"):
        load_tools_text = '[builtin.vision]\nmodels = ["image-local"]\n'
        (tmp_path / "mcp.toml").write_text(load_tools_text)
        load_tools(tmp_path / "mcp.toml", VENDORS, MODELS, services)


def test_speak_saves_audio(media):
    result = mcp_call(media, "audio", "speak", {"text": "Hello there, friend", "voice": "nova", "speed": 1.2,
                                                "instructions": "cheerful"}, {"X-Tokenia-Run": "t"})
    assert result["content"][0]["text"] == "Saved media/hello-there-friend.mp3 (audio-remote, 2.5 s)"
    assert (media.ws / "media" / "hello-there-friend.mp3").read_bytes() == MP3
    payload = json.loads(media.sent[-1].content)
    assert payload["model"] == "audio-model" and payload["input"] == "Hello there, friend"
    assert payload["instructions"] == "cheerful" and payload["speed"] == 1.2 and payload["voice"] == "nova"
    inline = mcp_call(media, "audio", "speak", {"text": "hi"})
    assert inline["content"][1] == {"type": "audio", "data": base64.b64encode(MP3).decode(), "mimeType": "audio/mpeg"}
    bad = mcp_call(media, "audio", "speak", {"text": "hi", "model": "nope"}, {"X-Tokenia-Run": "t"})
    assert bad["isError"] and "no audio model 'nope'" in bad["content"][0]["text"]


def test_describe_image_asks_a_model_that_sees(media):
    (media.ws / "fox.png").write_bytes(PNG)
    result = mcp_call(media, "vision", "describe_image", {"images": ["fox.png", "https://x.example/a.jpg"],
                                                          "question": "What animal?"}, {"X-Tokenia-Run": "t"})
    assert result["content"][0]["text"] == "A red fox."
    content = json.loads(media.sent[-1].content)["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "What animal?"}
    assert content[1]["image_url"]["url"] == "data:image/png;base64," + base64.b64encode(PNG).decode()
    assert content[2]["image_url"]["url"] == "https://x.example/a.jpg"
    bad = mcp_call(media, "vision", "describe_image", {"images": ["../x.png"]}, {"X-Tokenia-Run": "t"})
    assert bad["isError"] and "outside this run's workspace" in bad["content"][0]["text"]
    assert media.get("/v1/tools").json()["attach"] == {"opencode": ["vision"]}


def test_video_group_starts_waits_and_saves(media, monkeypatch):
    from tokenia.tools import video

    monkeypatch.setattr(video, "POLL_SECONDS", 0)
    run = {"X-Tokenia-Run": "t"}
    (media.ws / "start.png").write_bytes(PNG)
    started = mcp_call(media, "video", "start_video", {"prompt": "Waves at dusk, slow dolly in", "seconds": 5,
                                                       "first_frame": "start.png", "references": ["https://x/a.png"],
                                                       "audio": True, "folder": "clips"}, run)
    assert started["content"][0]["text"].startswith("Started video cgt-1 (video-remote, 5 s")
    payload = json.loads(media.sent[-1].content)
    assert payload["model"] == "video-model" and payload["seconds"] == 5 and payload["generate_audio"] is True
    assert payload["input_reference"] == "data:image/png;base64," + base64.b64encode(PNG).decode()
    assert payload["references"] == [{"image_url": "https://x/a.png"}]

    first = mcp_call(media, "video", "video_status", {"id": "cgt-1"}, run)["content"][0]["text"]
    assert first.startswith("Video cgt-1 is in progress for ")
    done = mcp_call(media, "video", "video_status", {"id": "cgt-1", "wait": 60}, run)["content"][0]["text"]
    assert done == ("Video cgt-1 is done (video-remote, 5 s, 16:9, 720p, seed 3). "
                    "Saved clips/waves-at-dusk-slow-dolly-in.mp4, clips/waves-at-dusk-slow-dolly-in-last.png")
    assert (media.ws / "clips" / "waves-at-dusk-slow-dolly-in.mp4").read_bytes() == MP4
    again = mcp_call(media, "video", "video_status", {"id": "cgt-1"}, run)["content"][0]["text"]
    assert again == done and len(list((media.ws / "clips").iterdir())) == 2  # saved once
    outside = mcp_call(media, "video", "video_status", {"id": "cgt-1"})["content"][0]["text"]
    assert outside.endswith("Download it from GET /v1/videos/cgt-1/content.")

    failed = mcp_call(media, "video", "video_status", {"id": "cgt-2"}, run)["content"][0]["text"]
    assert failed == "Video cgt-2 failed: sensitive content"
    assert mcp_call(media, "video", "cancel_video", {"id": "cgt-1"})["content"][0]["text"] == "Video cgt-1 cancelled."
    assert media.sent[-1].method == "DELETE"
    for bad, message in (({"model": "nope"}, "no video model 'nope'"), ({"first_frame": "../x.png"}, "outside"),
                         ({"folder": "/etc"}, "outside")):
        result = mcp_call(media, "video", "start_video", {"prompt": "x", **bad}, run)
        assert result["isError"] and message in result["content"][0]["text"], result


def test_mcp_toml_is_read_again_when_it_changes(hub, tmp_path):
    c = hub.hub
    live = c.app.state.hub
    path = tmp_path / "live-mcp.toml"
    path.write_text('[servers.kb]\nurl = "http://kb/mcp"\n')
    live.tools = replace(live.tools, path=path)
    live.stamp = None
    names = lambda: [d["name"] for d in c.get("/v1/tools").json()["data"] if not d["builtin"]]
    assert names() == ["kb"]
    path.write_text('[servers.kb]\nurl = "http://kb/mcp"\n[servers.tg]\nurl = "http://tg/mcp"\n'
                    'headers = { Authorization = "Bearer tg_secret" }\n[attach]\nclaude = ["tg"]\n')
    assert names() == ["kb", "tg"]  # no restart
    made = c.post("/v1/sessions", json={"vendor": "claude", "name": "new", "workspace": str(hub.workspace),
                                        "tools": ["tg"]})
    assert made.status_code == 201
    c.post("/v1/responses", json={"model": "claude", "conversation": "new", "input": "hi"})
    assert hub.calls()[-1]["mcp_config"]["mcpServers"]["tg"]["headers"] == {"Authorization": "Bearer tg_secret"}
    assert [t["name"] for t in c.get("/v1/tools").json()["data"] if t["builtin"]] == ["search", "image"]  # kept
    path.write_text('[servers.kb]\nurl = "http://kb/mcp"\n[servers.tg]\nurl = "http://tg/mcp"\nexclusive = true\n')
    mine = {d["name"]: d["exclusive"] for d in c.get("/v1/tools").json()["data"] if not d["builtin"]}
    assert mine == {"kb": False, "tg": True}

    path.write_text('[servers.tg]\nurl = 5\n')  # a mistake: the previous file stays
    assert names() == ["kb", "tg"]
    for log in (hub.hub_config.root / "log").glob("*"):
        assert "tg_secret" not in log.read_text()


def test_files_never_write_through_a_symlink_and_check_inputs(tmp_path):
    from mcp.server.fastmcp.exceptions import ToolError

    from tokenia.tools import files

    media, outside = tmp_path / "media", tmp_path / "outside"
    media.mkdir()
    outside.mkdir()
    (media / "fox.png").symlink_to(outside / "evil.desktop")  # dangling: write_bytes would create it
    (media / "fox-2.png").symlink_to(outside / "kept.txt")
    (outside / "kept.txt").write_text("mine")
    saved = files.save(media, "fox", "png", PNG)
    assert saved == media / "fox-3.png" and saved.read_bytes() == PNG and not saved.is_symlink()
    assert not (outside / "evil.desktop").exists() and (outside / "kept.txt").read_text() == "mine"

    assert files.stem("", "v1.2-final") == "v1.2-final" and files.stem("", "cover.PNG") == "cover"
    assert files.read_input(None, "data:image/png;base64," + base64.b64encode(PNG).decode()) == (PNG, "image/png")
    for given, message in (("data:image/png;base64,not*base64", "must be base64"), ("%%%", "must be base64"),
                           ("data:image/png;base64," + "A" * (files.MAX_INPUT * 4 // 3 + 8), "over 50 MB")):
        with pytest.raises(ToolError, match=message):
            files.read_input(None, given)


def test_video_ids_stay_video_ids_and_jobs_stay_per_workspace(media, monkeypatch, tmp_path):
    from tokenia.tools import video

    monkeypatch.setattr(video, "POLL_SECONDS", 0)
    before = len(media.sent)
    for tool in ("cancel_video", "video_status"):
        for bad in ("../sessions/foo", "a/b", "..", "x" * 129):
            result = mcp_call(media, "video", tool, {"id": bad}, {"X-Tokenia-Run": "t"})
            assert result["isError"] and "no video" in result["content"][0]["text"], (tool, bad)
    assert len(media.sent) == before  # nothing reached the API, let alone /v1/sessions

    mcp_call(media, "video", "start_video", {"prompt": "a boat", "name": "boat"}, {"X-Tokenia-Run": "t"})
    other = tmp_path / "other-ws"
    other.mkdir()
    media.app.state.hub.runs["t2"] = {"workspace": str(other), "scope": []}
    mine = mcp_call(media, "video", "video_status", {"id": "cgt-1", "wait": 60}, {"X-Tokenia-Run": "t"})
    theirs = mcp_call(media, "video", "video_status", {"id": "cgt-1"}, {"X-Tokenia-Run": "t2"})
    assert mine["content"][0]["text"].endswith("Saved media/boat.mp4, media/boat-last.png")
    assert theirs["content"][0]["text"].endswith("Saved media/video-cgt-1.mp4, media/video-cgt-1-last.png")
    assert (other / "media" / "video-cgt-1.mp4").read_bytes() == MP4


def test_speak_sends_only_what_was_changed_and_checks_the_folder_first(media):
    mcp_call(media, "audio", "speak", {"text": "plain"}, {"X-Tokenia-Run": "t"})
    assert json.loads(media.sent[-1].content) == {"model": "audio-model", "input": "plain", "response_format": "mp3"}
    mcp_call(media, "audio", "speak", {"text": "loud", "volume": 1.5, "pitch": -2}, {"X-Tokenia-Run": "t"})
    sent = json.loads(media.sent[-1].content)
    assert sent["volume"] == 1.5 and sent["pitch"] == -2 and "speed" not in sent
    before = len(media.sent)
    bad = mcp_call(media, "audio", "speak", {"text": "x", "folder": "/etc"}, {"X-Tokenia-Run": "t"})
    assert bad["isError"] and len(media.sent) == before  # refused before the paid call


def test_image_output_format_and_search_docs(hub, monkeypatch):
    from tokenia.tools import files

    c, ws = hub.hub, hub.workspace
    c.app.state.hub.runs["run-token"] = {"workspace": str(ws), "scope": []}
    before = len(SENT)
    bad = mcp_call(c, "image", "generate_image", {"prompt": "x", "folder": "../out"}, {"X-Tokenia-Run": "run-token"})
    assert bad["isError"] and len(SENT) == before  # the folder is checked before the call

    real_save = files.save
    exts = []
    monkeypatch.setattr(files, "save", lambda folder, base, ext, data: exts.append(ext) or real_save(folder, base, ext, data))
    from tokenia.tools import image

    original = image.call

    async def weird(hub_, path, **kwargs):
        result = await original(hub_, path, **kwargs)
        return {**result, "output_format": "png/../../x"}

    monkeypatch.setattr(image, "call", weird)
    mcp_call(c, "image", "generate_image", {"prompt": "odd format"}, {"X-Tokenia-Run": "run-token"})
    assert exts == ["png"] and (ws / "media" / "odd-format.png").exists()

    listed = c.post("/mcp/search", headers=MCP_HEADERS, json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    doc = listed.json()["result"]["tools"][0]["description"]
    cfg = hub.hub_config.tools.search
    assert f"(default {cfg.results}, at most {cfg.max_results})" in doc
