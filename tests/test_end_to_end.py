"""End-to-end tests with the REAL trained models (skipped if models/ is empty).

They check edge cases through the actual Flask API, exactly as the web page uses it.
"""
from pathlib import Path

import pytest

from app.app import create_app

MODELS = Path(__file__).resolve().parents[1] / "models"
HAS_URL = (MODELS / "url_cnn_bilstm.pt").exists()
HAS_EMAIL = (MODELS / "distilbert_email" / "config.json").exists()


@pytest.fixture(scope="module")
def client():
    if not HAS_URL:
        pytest.skip("URL model not trained")
    app = create_app(models_dir=str(MODELS))
    import app.app as m
    m.RATE_LIMIT = 10_000
    return app.test_client()


def _ok(r):
    assert r.status_code == 200, r.get_data(as_text=True)
    d = r.get_json()
    assert d["prediction"] in ("Phishing", "Legitimate", "Safe")
    assert 0.0 <= d["phishing_probability"] <= 1.0
    assert 0.5 <= d["confidence"] <= 1.0
    return d


@pytest.mark.parametrize("url", [
    "http://secure-paypa1-account-verify.com-login.xyz/signin",
    "https://www.wikipedia.org",
    "wikipedia.org",
    "HTTP://WWW.EXAMPLE.COM/",
    "http://192.168.10.5/login.php",
    "bit.ly/3xYz",
    "http://user@evil.example.com:8080/a?b=c#d",
    "http://xn--pypal-4ve.com/",
    "https://例子.测试/路径",
    "a." + "b" * 2000,
    "http://[::1]:8080/login",
    "http://pаypal-secure-login.com/x",
    "a" * 1500 + ".evil.ru",  # padded host: the real domain is at the end
])
def test_url_edge_cases(client, url):
    d = _ok(client.post("/api/predict_url", json={"url": url}))
    assert d["url"] == url.strip()


@pytest.mark.parametrize("bad", ["", "   ", "no dots", "has space.com x", "x" * 3000, "a.com\x00", "[not-an-ip]"])
def test_url_rejected(client, bad):
    assert client.post("/api/predict_url", json={"url": bad}).status_code == 400


EMAILS = {
    "phishing_with_link": "Subject: Account suspended\n\nDear customer, unusual activity was detected. Verify your "
                          "account within 24 hours: http://secure-paypa1-account-verify.com-login.xyz/signin",
    "no_links": "Hi team, the meeting is moved to Thursday at 3pm. Please bring the quarterly figures. Thanks, Anna",
    "html_with_mismatch": '<html><body><p>Please log in</p><a href="http://login-verify.xyz/p">www.paypal.com</a>'
                          "</body></html>",
    "xss_attempt": "<script>alert('x')</script><img src=x onerror=alert(1)> Click http://evil.xyz/a now please!!",
    "defanged": "Your parcel is waiting. Track it at hxxp://track-parcel[.]top/id=55 before it is returned.",
    "non_english": "Bonjour, votre compte bancaire a été bloqué. Cliquez ici pour le débloquer: http://banque-fr.xyz/x",
    "many_links": "Links: " + " ".join(f"http://site{i}.com/p" for i in range(80)),
    "long_text": "Hello. " * 2800,
    "only_a_link": "http://secure-paypa1-account-verify.com-login.xyz/signin",
    "only_html_tags": "<html><head><style>p{color:red}</style></head><body><div></div><br/><br/></body></html>",
    "emoji_and_symbols": "🎉🎉 Congratulations!!! You WON a $1000 gift card 🎁 claim at www.free-gift-claim.top/now ✅✅",
    "javascript_link": '<a href="javascript:alert(1)">www.mybank.com</a> please update your details today',
}


@pytest.mark.skipif(not HAS_EMAIL, reason="email model not trained")
@pytest.mark.parametrize("name", list(EMAILS))
def test_email_edge_cases(client, name):
    d = _ok(client.post("/api/predict_email", json={"text": EMAILS[name]}))
    assert d["email_risk"] is not None
    assert len(d["urls"]) <= 50
    if name == "no_links":
        assert d["urls"] == [] and d["url_risk"] is None
    if name == "html_with_mismatch":
        assert d["link_mismatches"], "link-text mismatch should be detected"
    if name == "defanged":
        assert d["urls"] and "track-parcel.top" in d["urls"][0]["url"]
    if name == "xss_attempt":
        # The API returns data only; the page renders it with textContent, so scripts never run.
        assert r"<script>" not in str(d.get("suspicious_words"))


@pytest.mark.skipif(not HAS_EMAIL, reason="email model not trained")
def test_email_rejected(client):
    assert client.post("/api/predict_email", json={"text": "too short"}).status_code == 400
    assert client.post("/api/predict_email", json={"text": "x" * 20001}).status_code == 400
    assert client.post("/api/predict_email", json={"text": 12345}).status_code == 400
    assert client.post("/api/predict_email", json=["not", "an", "object"]).status_code == 400


@pytest.mark.skipif(not HAS_EMAIL, reason="email model not trained")
def test_fast_verdict_and_separate_explanation(client):
    body = {"text": EMAILS["phishing_with_link"]}
    d = _ok(client.post("/api/predict_email?explain=0", json=body))
    assert d["influential_words"] == []
    e = client.post("/api/explain_email", json=body).get_json()
    assert e["influential_words"], "LIME should return words"


def test_wrong_method_and_unknown_path(client):
    assert client.get("/api/predict_url").status_code == 405
    assert client.get("/no-such-page").status_code == 404


def test_health_reports_models(client):
    h = client.get("/api/health").get_json()
    assert h["ready"] is True and h["url_model"] is True
    assert h["email_model"] is HAS_EMAIL
