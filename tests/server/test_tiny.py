from fastapi.testclient import TestClient

from folio.server.__main__ import build_tiny_app, parse_args


def test_tiny_server_answers_a_completion():
    with TestClient(build_tiny_app(parse_args(["--tiny"]))) as client:
        assert client.get("/v1/engine/config").json()["model"] == "tiny-random"
        r = client.post("/v1/completions", json={"model": "tiny", "prompt": "hi", "max_tokens": 4})
    assert r.status_code == 200
    assert r.json()["usage"]["completion_tokens"] == 4
