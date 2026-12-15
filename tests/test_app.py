"""Flask API tests with a fake detector (no trained models needed)."""
import pytest

from app.app import create_app


class FakeDetector:
    def status(self):
        return {"url_model": True, "email_model": True, "fusion_model": True}

    def predict_url(self, url):
        return {"type": "url", "url": url, "prediction": "Phishing", "phishing_probability": 0.9}

    def predict_email(self, text, explain=True):
        return {"type": "email", "prediction": "Safe", "phishing_probability": 0.1, "explained": explain}

    def explain_email_words(self, text):
        return [{"word": "verify", "weight": 0.3}, {"word": "meeting", "weight": -0.2}]


def test_fast_verdict_then_explanation():
    c = create_app(detector=FakeDetector()).test_client()
    body = {"text": "Hello, here are the meeting notes for today."}
    assert c.post("/api/predict_email?explain=0", json=body).get_json()["explained"] is False
    assert c.post("/api/predict_email", json=body).get_json()["explained"] is True
    d = c.post("/api/explain_email", json=body).get_json()
    assert [w["word"] for w in d["suspicious_words"]] == ["verify"] and len(d["influential_words"]) == 2
    assert c.post("/api/explain_email", json={"text": ""}).status_code == 400


@pytest.fixture
def client():
    return create_app(detector=FakeDetector()).test_client()


def test_homepage_and_security_headers(client):
    r = client.get("/")
    assert r.status_code == 200 and b"Phishing Detection System" in r.data
    assert "default-src 'self'" in r.headers["Content-Security-Policy"]
    assert r.headers["X-Content-Type-Options"] == "nosniff"


def test_health(client):
    assert client.get("/api/health").get_json()["ready"] is True


def test_predict_url_ok_and_validation(client):
    assert client.post("/api/predict_url", json={"url": "http://a.com/x"}).get_json()["prediction"] == "Phishing"
    assert client.post("/api/predict_url", json={"url": ""}).status_code == 400
    assert client.post("/api/predict_url", json={"url": "no dots here"}).status_code == 400
    assert client.post("/api/predict_url", json={"url": "http://3232235777/login"}).status_code == 200  # an IP
    assert client.post("/api/predict_url", json={"url": "http://hello"}).status_code == 400
    assert client.post("/api/predict_url", json={"url": "a.com/" + "x" * 3000}).status_code == 400
    assert client.post("/api/predict_url", json={"nope": 1}).status_code == 400
    assert client.post("/api/predict_url", data="not json").status_code == 400


def test_predict_email_ok_and_validation(client):
    r = client.post("/api/predict_email", json={"text": "Hello, here are the meeting notes for today."})
    assert r.get_json()["prediction"] == "Safe"
    assert client.post("/api/predict_email", json={"text": "short"}).status_code == 400
    assert client.post("/api/predict_email", json={"text": "x" * 20001}).status_code == 400
    assert client.post("/api/predict_email", json={"text": "bad \x00 control chars here ok"}).status_code == 400


def test_missing_models_gives_clear_503(tmp_path):
    c = create_app(models_dir=str(tmp_path)).test_client()
    r = c.post("/api/predict_url", json={"url": "a.com"})
    assert r.status_code == 503 and "URL model not found" in r.get_json()["error"]


def test_rate_limit(monkeypatch):
    import app.app as m
    monkeypatch.setattr(m, "RATE_LIMIT", 3)
    c = create_app(detector=FakeDetector()).test_client()
    codes = [c.post("/api/predict_url", json={"url": "a.com"}).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]
