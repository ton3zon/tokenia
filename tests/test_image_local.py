"""A local model server (`local = true`), here a fake one: image-local passed through, its status,
LoRAs, load/unload and manual."""

from __future__ import annotations

import json
from dataclasses import replace

import httpx
import pytest
from fastapi.testclient import TestClient

from tokenia.app import create_app
from tokenia.config import load_config

LOCAL = "http://local.example:9910"
MODEL = "qwen-x"
HELP = f"""# Local image server

**Contents:** whatever

## Images: `{MODEL}`

```sh
curl {LOCAL}/v1/images/generations -d '{{"model": "{MODEL}"}}'
```

LoRAs go in `/srv/models/{MODEL}/loras`.
"""


class Fake:
    """Answers like the local image server; records every request."""

    def __init__(self):
        self.requests: list[httpx.Request] = []
        self.up = True

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if not self.up:
            raise httpx.ConnectError("refused")
        self.requests.append(request)
        path = request.url.path
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": MODEL, "status": "unloaded", "loras": ["ink"],
                                                       "memory": {"status": "unloaded"},
                                                       "prompt_expander": {"status": "loaded"}}]})
        if path in ("/v1/images/generations", "/v1/images/edits"):
            if request.headers["content-type"].startswith("application/json"):
                body = json.loads(request.content)
                if body.get("size") == "bad":
                    return httpx.Response(400, json={"error": {"message": "size: bad", "type": "invalid_request_error",
                                                               "param": "size"}})
            return httpx.Response(200, json={"created": 1, "model": MODEL, "data": [{"b64_json": "eA=="}]})
        if path == "/v1/models/load":
            return httpx.Response(200, json={"loaded": [json.loads(request.content)["model"]], "seconds": 1.0})
        if path == "/v1/models/unload":
            return httpx.Response(200, json={"unloaded": [MODEL, "prompt-expander"], "body": request.content.decode()})
        if path == "/v1/loras":
            return httpx.Response(200, json={"data": [{"name": "ink", "model": MODEL}], "folder": f"/x/{MODEL}/loras"})
        if path == "/help.md":
            return httpx.Response(200, text=HELP)
        return httpx.Response(404, json={"error": {"message": f"fake has no {path}"}})


@pytest.fixture
def local(tmp_path):
    (tmp_path / "providers").mkdir()
    (tmp_path / "providers" / "local-images.toml").write_text(f'base_url = "{LOCAL}/v1"\nlocal = true\ntimeout_seconds = 1800\n'
                                                      f'[models.image-local]\ntype = "image"\nmodel = "{MODEL}"\n')
    config = replace(load_config(tmp_path / "config.toml"), root=tmp_path / "data", models={})
    fake = Fake()
    with TestClient(create_app(config, transport=httpx.MockTransport(fake)), client=("127.0.0.1", 1)) as client:
        client.fake = fake
        yield client


def test_generation_passes_every_field_through(local):
    r = local.post("/v1/images/generations", json={"model": "image-local", "prompt": "a fox", "loras": ["ink:0.8"],
                                                    "seed": 7})
    assert r.status_code == 200 and r.json()["model"] == "image-local"
    sent = local.fake.requests[-1]
    assert str(sent.url) == f"{LOCAL}/v1/images/generations"
    assert json.loads(sent.content) == {"model": MODEL, "prompt": "a fox", "loras": ["ink:0.8"], "seed": 7}


def test_multipart_edit_resends_files_and_fields(local):
    r = local.post("/v1/images/edits", data={"model": "image-local", "prompt": "a hat", "n": "2"},
                   files=[("image[]", ("a.png", b"PNG-A", "image/png")), ("image[]", ("b.png", b"PNG-B", "image/png")),
                          ("mask", ("m.png", b"MASK", "image/png"))])
    assert r.status_code == 200, r.text
    sent = local.fake.requests[-1]
    assert str(sent.url) == f"{LOCAL}/v1/images/edits" and sent.headers["content-type"].startswith("multipart/form-data")
    body = sent.content
    assert all(part in body for part in (b"PNG-A", b"PNG-B", b"MASK", f"{MODEL}".encode(), b"a hat"))
    assert body.count(b'name="image"') == 2 and b'name="mask"' in body  # image[] arrives as image


def test_errors_keep_their_status_and_down_is_503(local):
    r = local.post("/v1/images/generations", json={"model": "image-local", "prompt": "x", "size": "bad"})
    assert r.status_code == 400 and r.json()["error"]["param"] == "size"
    local.fake.up = False
    r = local.post("/v1/images/generations", json={"model": "image-local", "prompt": "x"})
    assert r.status_code == 503 and "is not answering" in r.json()["error"]["message"]
    assert local.get("/health").json()["models"]["image-local"] == "unavailable"
    assert "not answering" in local.get("/help.md").text


def test_status_models_loras_load_and_unload(local):
    assert local.get("/health").json()["models"]["image-local"] == "unloaded"
    entry = next(m for m in local.get("/v1/models").json()["data"] if m["id"] == "image-local")
    assert entry["loras"] == ["ink"] and entry["prompt_expander"]["status"] == "loaded"
    assert local.get("/v1/loras").json() == {"data": [{"name": "ink", "model": "image-local"}],
                                              "folder": f"/x/{MODEL}/loras"}  # paths keep the server's name
    assert local.post("/v1/models/load", json={"model": "image-local"}).json()["loaded"] == ["image-local"]
    assert json.loads(local.fake.requests[-1].content) == {"model": MODEL}
    r = local.post("/v1/models/unload").json()
    assert r["unloaded"] == ["image-local", "prompt-expander"] and r["body"] == "{}"
    local.post("/v1/models/load", json={"model": "prompt-expander"})  # a name of the server's own, as it is
    assert json.loads(local.fake.requests[-1].content) == {"model": "prompt-expander"}


def test_manual_shows_the_servers_sections_as_image_local(local):
    text = local.get("/help.md").text
    assert "## Images: `image-local`" in text and '"model": "image-local"' in text
    assert "http://testserver/v1/images/generations" in text and f"/srv/models/{MODEL}/loras" in text
    assert "**Contents:** whatever" not in text
