"""Models at providers (providers/<name>.toml) against fake providers: chat, images, speech, video."""

from __future__ import annotations

import json
from dataclasses import replace

import httpx
import pytest
from fastapi.testclient import TestClient

from tokenia.app import create_app
from tokenia.config import load_config

ALPHA = "https://alpha.example/v1"
BETA = "https://beta.example/v1"
ADAPTER = "http://adapter.example:9950/v1"
PNG = b"\x89PNG\r\n\x1a\nfake"
MP3 = b"ID3fake-mp3"


class Fake:
    """Answers like three chat providers (alpha, beta, a LAN one) and an OpenAI-format media provider; records every request."""

    def __init__(self):
        self.requests: list[httpx.Request] = []
        self.video = {"id": "cgt-1", "object": "video", "model": "video-model-x", "status": "in_progress"}

    def body(self, index=-1):
        return json.loads(self.requests[index].content)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        url = str(request.url).split("?")[0]
        if url == ALPHA + "/chat/completions":
            body = json.loads(request.content)
            if body["messages"][0]["content"] == "long":
                return httpx.Response(400, json={"error": {"message": "Total tokens of multi-modal content and text exceed "
                                                           "max message tokens. Request id: 0217", "code": "InvalidParameter"}})
            if body.get("stream") and body["messages"][0]["content"] == "cut":
                class Cut(httpx.AsyncByteStream):
                    async def __aiter__(self):
                        yield b'data: {"choices":[{"delta":{"content":"hal"}}]}\n\n'
                        raise httpx.ReadTimeout("gone")
                return httpx.Response(200, stream=Cut(), headers={"content-type": "text/event-stream"})
            if body.get("stream"):
                return httpx.Response(200, text='data: {"model":"chat-model","choices":[{"delta":{"content":"chat-model"}}]}\n\n'
                                                 'data: [DONE]\n\n',
                                      headers={"content-type": "text/event-stream"})
            if body["messages"][0]["content"] == "bad":
                return httpx.Response(400, json={"error": {"message": "messages are invalid", "code": "InvalidParameter"}})
            return httpx.Response(200, json={"id": "c1", "model": body["model"], "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "pong " + body["model"]}, "finish_reason": "stop"}]})
        if url == BETA + "/chat/completions":
            body = json.loads(request.content)
            if body["messages"][0]["content"] == "broke":
                return httpx.Response(402, json={"error": {"message": "Key budget exhausted", "type": "insufficient_quota"}})
            if body["messages"][0]["content"] == "long":
                return httpx.Response(400, json={"error": {"message": "This model's maximum context length is 1048576 "
                                                           "tokens. However, you requested 1100000 tokens."}})
            return httpx.Response(200, json={"model": body["model"], "choices": []})
        if url == "http://lan.example/v1/chat/completions":
            return httpx.Response(200, json={"model": json.loads(request.content)["model"], "choices": []})
        if url in (ADAPTER + "/images/generations", ADAPTER + "/images/edits"):
            if request.headers["content-type"].startswith("application/json") and json.loads(request.content).get("mask"):
                return httpx.Response(400, json={"error": {"message": "this model has no mask input", "param": "mask",
                                                           "type": "invalid_request_error"}})
            return httpx.Response(200, json={"model": "image-model-x", "data": [{"b64_json": "eA=="}]})
        if url == ADAPTER + "/audio/speech":
            if request.headers.get("authorization") != "Bearer adapter-key":
                return httpx.Response(401, json={"error": {"message": "invalid api key"}})
            return httpx.Response(200, content=MP3, headers={"content-type": "audio/mpeg", "x-audio-duration": "1.5"})
        if url == ADAPTER + "/videos":
            return httpx.Response(200, json={**self.video, "status": "queued"})
        if url == ADAPTER + "/videos/cgt-1":
            if request.method == "DELETE":
                return httpx.Response(200, json={"id": "cgt-1", "object": "video.deleted", "deleted": True})
            return httpx.Response(200, json=self.video)
        if url == ADAPTER + "/videos/cgt-1/content":
            if self.video["status"] != "completed":
                return httpx.Response(409, json={"error": {"message": "not ready", "code": "video_not_ready"}})
            return httpx.Response(200, content=b"MP4DATA" if request.url.params.get("variant", "video") == "video" else PNG,
                                  headers={"content-type": "video/mp4"})
        return httpx.Response(404, json={"error": {"message": f"fake has no {url}"}})


def providers(folder):
    (folder / "providers").mkdir(exist_ok=True)
    (folder / "providers" / "alpha.toml").write_text(
        f'name = "Alpha"\nbase_url = "{ALPHA}/"\napi_key = "alpha-key"\n'
        '[models.chat-free]\nmodel = "chat-model"\ndescription = "Chat"\n')
    (folder / "providers" / "beta.toml").write_text(
        f'name = "Beta"\nbase_url = "{BETA}"\napi_key = "beta-key"\n[body]\nprovider = {{ zdr = true }}\n'
        '[models.chat-pro]\nmodel = "beta/model-x"\n')
    (folder / "providers" / "lan-chat.toml").write_text(
        'base_url = "http://lan.example/v1"\n[models.chat-local]\nmodel = "chat"\n')
    (folder / "providers" / "media.toml").write_text(
        f'base_url = "{ADAPTER}"\napi_key = "adapter-key"\n'
        '[models.image-remote]\ntype = "image"\nmodel = "image-model-x"\n'
        '[models.audio-remote]\ntype = "audio"\nmodel = "audio-model-x"\n'
        '[models.video-remote]\ntype = "video"\nmodel = "video-model-x"\n')


@pytest.fixture
def remote(tmp_path):
    providers(tmp_path)
    # No agents: their startup would run the real CLIs.
    config = replace(load_config(tmp_path / "config.toml"), root=tmp_path / "data", models={})
    fake = Fake()
    with TestClient(create_app(config, transport=httpx.MockTransport(fake)), client=("127.0.0.1", 1)) as client:
        client.fake = fake
        yield client


def test_provider_files(tmp_path):
    providers(tmp_path)
    services = load_config(tmp_path / "config.toml").services
    assert sorted(services) == ["audio-remote", "chat-free", "chat-local", "chat-pro", "image-remote", "video-remote"]
    free = services["chat-free"]
    assert (free.provider, free.who, free.base_url, free.api_key, free.type) == \
        ("alpha", "Alpha", ALPHA, "alpha-key", "chat")
    assert services["chat-local"].api_key is None and services["chat-local"].who == "lan-chat"
    assert services["chat-pro"].body == {"provider": {"zdr": True}}

    (tmp_path / "providers" / "beta.toml").write_text('base_url = "https://x/v1"\nenabled = false\n'
                                                       '[models.chat-pro]\nmodel = "m"\n')
    assert "chat-pro" not in load_config(tmp_path / "config.toml").services  # a provider switched off
    for text, error in (('base_url = "https://x/v1"\n[models.chat-free]\nmodel = "m"\n', "already in providers/alpha.toml"),
                        ('base_url = "https://x/v1"\n[models.x]\ntype = "music"\nmodel = "m"\n', "type must be"),
                        ('base_url = "https://x/v1"\n[models.x]\n', "needs a model"),
                        ('base_url = "x"\n', "base_url must be"),
                        ('base_url = "https://x/v1"\nkey = "k"\n', "unknown setting key")):
        (tmp_path / "providers" / "beta.toml").write_text(text)
        with pytest.raises(ValueError, match=error):
            load_config(tmp_path / "config.toml")


def test_models_list_provider_models(remote):
    data = {m["id"]: m for m in remote.get("/v1/models").json()["data"]}
    assert data["image-remote"] == {**data["image-remote"], "type": "image", "provider": "media", "model": "image-model-x"}
    assert data["chat-local"]["provider"] == "lan-chat" and data["chat-local"]["model"] == "chat"
    assert remote.get("/health").json()["models"]["video-remote"] == "ready"


def test_chat_is_proxied_with_the_providers_model(remote):
    r = remote.post("/v1/chat/completions", json={"model": "chat-free", "temperature": 0.2, "thinking": {"type": "disabled"},
                                                  "messages": [{"role": "user", "content": "ping"}]})
    assert r.json()["choices"][0]["message"]["content"] == "pong chat-model"  # text untouched
    assert r.json()["model"] == "chat-free"  # our name for it
    sent = remote.fake.body()
    assert sent["model"] == "chat-model" and sent["temperature"] == 0.2 and sent["thinking"] == {"type": "disabled"}
    assert remote.fake.requests[-1].headers["authorization"] == "Bearer alpha-key"

    stream = remote.post("/v1/chat/completions", json={"model": "chat-free", "stream": True,
                                                       "messages": [{"role": "user", "content": "x"}]})
    assert stream.headers["content-type"].startswith("text/event-stream") and stream.text.endswith("data: [DONE]\n\n")
    assert json.loads(stream.text.split("\n")[0][5:]) == {"model": "chat-free", "choices": [{"delta": {"content": "chat-model"}}]}
    cut = remote.post("/v1/chat/completions", json={"model": "chat-free", "stream": True,
                                                    "messages": [{"role": "user", "content": "cut"}]})
    last = json.loads(cut.text.strip().split("\n")[-1][5:])  # a provider that breaks off: an error event ends it
    assert last["error"]["type"] == "timeout_error"

    local = remote.post("/v1/chat/completions", json={"model": "chat-local", "messages": [{"role": "user", "content": "x"}]})
    assert local.json()["model"] == "chat-local" and "authorization" not in remote.fake.requests[-1].headers

    bad = remote.post("/v1/chat/completions", json={"model": "chat-free", "messages": [{"role": "user", "content": "bad"}]})
    assert bad.status_code == 400 and bad.json()["error"]["message"] == "Alpha: messages are invalid"
    assert bad.json()["error"]["code"] == "InvalidParameter"

    for stream in (False, True):
        long = remote.post("/v1/chat/completions", json={"model": "chat-free", "stream": stream,
                                                          "messages": [{"role": "user", "content": "long"}]})
        error = long.json()["error"]
        assert long.status_code == 400 and error["code"] == "context_length_exceeded"
        assert "exceeds the context window of chat-free" in error["message"] and "Request id: 0217" in error["message"]


def test_chat_models_are_not_agents(remote):
    r = remote.post("/v1/responses", json={"model": "chat-free", "input": "x"})
    assert r.status_code == 400 and "not an agent" in r.json()["error"]["message"]


def test_images_pass_through(remote):
    r = remote.post("/v1/images/generations", json={"model": "image-remote", "prompt": "a fox", "size": "2K",
                                                    "watermark": False, "anything": [1, 2]})
    assert r.status_code == 200 and r.json()["model"] == "image-remote"
    assert remote.fake.body() == {"model": "image-model-x", "prompt": "a fox", "size": "2K", "watermark": False,
                                  "anything": [1, 2]}
    assert remote.fake.requests[-1].headers["authorization"] == "Bearer adapter-key"

    r = remote.post("/v1/images/edits", data={"prompt": "make it blue", "n": "1"},
                    files=[("image[]", ("a.png", PNG, "image/png")), ("image[]", ("b.png", PNG, "image/png"))])
    assert r.status_code == 200, r.text  # the only image model: no model needed
    sent = remote.fake.requests[-1]
    assert sent.headers["content-type"].startswith("multipart/form-data") and sent.content.count(b'name="image"') == 2
    assert b"image-model-x" in sent.content

    masked = remote.post("/v1/images/edits", json={"prompt": "x", "images": ["https://a/b.png"], "mask": "https://a/m.png"})
    assert masked.status_code == 400 and masked.json()["error"]["param"] == "mask"
    assert masked.json()["error"]["message"] == "media: this model has no mask input"
    wrong = remote.post("/v1/images/generations", json={"model": "chat-free", "prompt": "x"})
    assert wrong.status_code == 400 and "cannot do image" in wrong.json()["error"]["message"]


def test_speech(remote):
    r = remote.post("/v1/audio/speech", json={"model": "audio-remote", "input": "Hello there.", "voice": "alloy",
                                              "pitch": 2})
    assert r.status_code == 200 and r.content == MP3
    assert r.headers["content-type"] == "audio/mpeg" and r.headers["x-audio-duration"] == "1.5"
    assert remote.fake.body() == {"model": "audio-model-x", "input": "Hello there.", "voice": "alloy", "pitch": 2}


def test_provider_key_rejection_is_502(tmp_path):
    providers(tmp_path)
    text = (tmp_path / "providers" / "media.toml").read_text().replace("adapter-key", "wrong")
    (tmp_path / "providers" / "media.toml").write_text(text)
    config = replace(load_config(tmp_path / "config.toml"), root=tmp_path / "data", models={})
    with TestClient(create_app(config, transport=httpx.MockTransport(Fake())), client=("127.0.0.1", 1)) as client:
        r = client.post("/v1/audio/speech", json={"input": "hi"})
    assert r.status_code == 502 and "media refused Tokenia's API key" in r.json()["error"]["message"]


def test_video_lifecycle(remote):
    r = remote.post("/v1/videos", data={"prompt": "waves", "seconds": "5", "size": "1280x720"},
                    files={"input_reference": ("f.png", PNG, "image/png")})
    assert r.status_code == 200, r.text
    assert r.json() == {"id": "cgt-1", "object": "video", "model": "video-remote", "status": "queued"}
    assert b'name="input_reference"' in remote.fake.requests[-1].content

    assert remote.get("/v1/videos/cgt-1").json()["model"] == "video-remote"
    early = remote.get("/v1/videos/cgt-1/content")
    assert early.status_code == 409 and early.json()["error"]["code"] == "video_not_ready"

    remote.fake.video["status"] = "completed"
    content = remote.get("/v1/videos/cgt-1/content")
    assert content.content == b"MP4DATA" and content.headers["content-type"] == "video/mp4"
    assert remote.get("/v1/videos/cgt-1/content", params={"variant": "last_frame"}).content == PNG
    assert remote.fake.requests[-1].url.params["variant"] == "last_frame"
    assert remote.delete("/v1/videos/cgt-1").json()["deleted"] is True
    assert remote.get("/v1/videos/..%2Fsecret").status_code == 404
    n = len(remote.fake.requests)
    assert remote.get("/v1/videos/%2e%2e/content").status_code == 404 and len(remote.fake.requests) == n
    assert remote.get("/v1/videos/cgt-9").status_code == 404


def test_a_provider_body_wins_inside_the_callers_tables(remote):
    r = remote.post("/v1/chat/completions", json={"model": "chat-pro", "provider": {"zdr": False, "sort": "price"},
                                                  "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 200 and r.json()["model"] == "chat-pro"
    assert remote.fake.body()["provider"] == {"zdr": True, "sort": "price"}  # the caller can't turn it off
    assert remote.fake.requests[-1].headers["authorization"] == "Bearer beta-key"

    broke = remote.post("/v1/chat/completions", json={"model": "chat-pro", "messages": [{"role": "user", "content": "broke"}]})
    assert broke.status_code == 402 and broke.json()["error"]["type"] == "insufficient_quota"
    long = remote.post("/v1/chat/completions", json={"model": "chat-pro", "messages": [{"role": "user", "content": "long"}]})
    assert long.status_code == 400 and long.json()["error"]["code"] == "context_length_exceeded"


def test_defaults_are_neutral(tmp_path, monkeypatch):
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    config = load_config(tmp_path / "none.toml")
    assert config.host == "127.0.0.1" and [str(n) for n in config.allowed_clients] == ["127.0.0.0/8", "::1/128"]
    assert config.services == {} and not any(m.vendor == "opencode" for m in config.models.values())
    assert str(config.root).endswith("/.local/share/tokenia") and config.tools.builtin == ()
