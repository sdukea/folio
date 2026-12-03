import pytest
from fastapi.testclient import TestClient

from folio.server.app import create_app
from folio.server.fake_engine import FakeEngine
from folio.server.schemas import normalize_stop


@pytest.fixture
def client():
    with TestClient(create_app(FakeEngine(delay_s=0))) as c:
        yield c


def test_completion_shape(client):
    r = client.post("/v1/completions", json={"model": "folio", "prompt": "Hi there"})
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "text_completion"
    assert body["id"].startswith("cmpl-")
    assert len(body["choices"]) == 1
    assert body["choices"][0]["text"] == "Hello from Folio!"
    usage = body["usage"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]


def test_max_tokens_length(client):
    r = client.post("/v1/completions", json={"model": "folio", "prompt": "Hi", "max_tokens": 2})
    choice = r.json()["choices"][0]
    assert (choice["text"], choice["finish_reason"]) == ("Hello from", "length")


@pytest.mark.parametrize(
    "body",
    [
        {"model": "folio", "prompt": "Hi", "max_tokens": 0},
        {"model": "folio", "prompt": "Hi", "n": 2},
        {"model": "folio", "prompt": "Hi", "temperature": 3},
        {"model": "folio"},
    ],
)
def test_validation_errors(client, body):
    assert client.post("/v1/completions", json=body).status_code == 422


def test_stop_normalization():
    assert normalize_stop("x") == ("x",)
    assert normalize_stop(["a", "b"]) == ("a", "b")
    assert normalize_stop(None) == ()
