"""Flask backend (Phase 10).

Simple idea: Flask is a small web server. When the browser asks for "/" it
sends back the web page. When the page's JavaScript sends text to
/api/predict_url or /api/predict_email, Flask runs the models and replies
with JSON (a structured text format JavaScript can read).

Run from the project root:
    python app\\app.py
then open http://127.0.0.1:5000
"""
from __future__ import annotations

import os
import re
import sys
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MAX_URL_LEN = 2048
MAX_EMAIL_LEN = 20000
RATE_LIMIT = int(os.environ.get("PHISH_RATE_LIMIT", 30))  # requests per minute per IP


def _bad(msg, code=400):
    return jsonify({"error": msg}), code


def _has_control_chars(s: str) -> bool:
    return any(ord(c) < 32 and c not in "\t\n\r" for c in s)


def create_app(detector=None, models_dir=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 128 * 1024  # reject huge requests
    state = {"detector": detector, "error": None}
    lock = threading.Lock()
    hits = defaultdict(deque)
    models_dir = models_dir or os.environ.get("PHISH_MODELS_DIR", str(ROOT / "models"))

    def get_detector():
        """Load the models once, the first time they are needed."""
        with lock:
            if state["detector"] is None and state["error"] is None:
                try:
                    from src.predictor import PhishingDetector
                    state["detector"] = PhishingDetector(models_dir)
                except Exception as e:  # noqa: BLE001 - show a clear message instead of crashing
                    state["error"] = str(e)
        return state["detector"]

    def rate_limited() -> bool:
        now = time.time()
        # Forget IPs with no request in the last minute, so this table can't grow forever.
        for ip in [ip for ip, old in hits.items() if now - old[-1] > 60]:
            del hits[ip]
        q = hits[request.remote_addr or "?"]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= RATE_LIMIT:
            return True
        q.append(now)
        return False

    @app.after_request
    def security_headers(resp):
        resp.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
            "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["X-Frame-Options"] = "DENY"
        return resp

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def health():
        det = get_detector()
        if det is None:
            return jsonify({"ready": False, "error": state["error"]}), 503
        return jsonify({"ready": True, **det.status()})

    def _json_field(name, max_len):
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or not isinstance(data.get(name), str):
            return None, _bad(f"Send JSON like {{\"{name}\": \"...\"}}")
        value = data[name].strip()
        if not value:
            return None, _bad(f"The {name} is empty.")
        if len(value) > max_len:
            return None, _bad(f"The {name} is too long (max {max_len} characters).")
        if _has_control_chars(value):
            return None, _bad(f"The {name} contains invalid control characters.")
        return value, None

    @app.post("/api/predict_url")
    def predict_url():
        if rate_limited():
            return _bad("Too many requests. Please wait a minute.", 429)
        url, err = _json_field("url", MAX_URL_LEN)
        if err:
            return err
        from src.preprocessing import get_host
        # A URL has no spaces and contains a dot (example.com), an IPv6 address in brackets ([::1])
        # or an IP address written as one number (http://3232235777 is 192.168.1.1).
        if any(c.isspace() for c in url) or not (
                "." in url or re.search(r"\[[0-9a-fA-F:.]+\]", url) or ("://" in url and "." in get_host(url))):
            return _bad("That does not look like a URL (no spaces, must contain a dot).")
        det = get_detector()
        if det is None:
            return _bad(f"Models are not ready: {state['error']}", 503)
        # The URL is only analysed as text. It is NEVER opened or fetched (prevents SSRF).
        return jsonify(det.predict_url(url))

    @app.post("/api/predict_email")
    def predict_email():
        if rate_limited():
            return _bad("Too many requests. Please wait a minute.", 429)
        text, err = _json_field("text", MAX_EMAIL_LEN)
        if err:
            return err
        if len(text) < 20:
            return _bad("Please paste a longer email (at least 20 characters).")
        det = get_detector()
        if det is None:
            return _bad(f"Models are not ready: {state['error']}", 503)
        # ?explain=0 returns the verdict fast; the page then asks /api/explain_email for the LIME words.
        explain = request.args.get("explain", "1") != "0"
        try:
            return jsonify(det.predict_email(text, explain=explain))
        except RuntimeError as e:
            return _bad(str(e), 503)

    @app.post("/api/explain_email")
    def explain_email_route():
        if rate_limited():
            return _bad("Too many requests. Please wait a minute.", 429)
        text, err = _json_field("text", MAX_EMAIL_LEN)
        if err:
            return err
        det = get_detector()
        if det is None:
            return _bad(f"Models are not ready: {state['error']}", 503)
        try:
            words = det.explain_email_words(text)
        except RuntimeError as e:
            return _bad(str(e), 503)
        return jsonify({"influential_words": words, "suspicious_words": [w for w in words if w["weight"] > 0]})

    @app.errorhandler(413)
    def too_large(_):
        return _bad("Request too large.", 413)

    @app.errorhandler(500)
    def server_error(_):
        return _bad("Internal error while analysing. Check the server terminal.", 500)

    return app


app = create_app()

if __name__ == "__main__":
    # 127.0.0.1 = only your own computer can open it. debug=False for safety.
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
