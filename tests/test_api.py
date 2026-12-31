"""Fast tests that use a fake model, so they need no GPU or download."""
import pytest
from fastapi.testclient import TestClient

from app.main import clean, create_app


class FakeClassifier:
    def predict(self, texts):
        return [("delivery", 0.95) if "parcel" in t else ("other", 0.40) for t in texts]


@pytest.fixture
def client():
    with TestClient(create_app(FakeClassifier())) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_confident_prediction(client):
    r = client.post("/predict", json={"text": "Where is my parcel?"})
    assert r.status_code == 200
    assert r.json() == {"category": "delivery", "confidence": 0.95, "needs_review": False}


def test_low_confidence_needs_review(client):
    assert client.post("/predict", json={"text": "Hmm"}).json()["needs_review"] is True


def test_batch_keeps_order(client):
    r = client.post("/predict/batch", json={"texts": ["Hmm", "my parcel"]})
    assert [p["category"] for p in r.json()] == ["other", "delivery"]


@pytest.mark.parametrize("text", ["", "   ", "x" * 2001, "@AmazonHelp https://t.co/abc"])
def test_bad_messages_are_rejected(client, text):
    assert client.post("/predict", json={"text": text}).status_code == 422


@pytest.mark.parametrize("texts", [[], ["hi"] * 65])
def test_bad_batch_sizes_are_rejected(client, texts):
    assert client.post("/predict/batch", json={"texts": texts}).status_code == 422


def test_clean_matches_training():
    assert clean("@AmazonHelp  late &amp; broken\n https://t.co/x") == "late & broken"
