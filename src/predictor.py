"""One object that loads every trained model and answers the website's questions.

Flask (app/app.py) only talks to this class, so the web code stays simple.
"""
from __future__ import annotations

import os
from pathlib import Path

from src.explainability import DISCLAIMER, explain_email, explain_url
from src.fusion import FEATURE_NAMES, FusionModel, build_features
from src.preprocessing import clean_email, url_lexical_features
from src.url_extraction import extract_urls, find_link_mismatches
from src.url_model import URLDetector

URL_MODEL_FILE = "url_cnn_bilstm.pt"
EMAIL_MODEL_DIR = "distilbert_email"
FUSION_FILE = "fusion.joblib"


def risk_level(p: float) -> str:
    return "high" if p >= 0.8 else "medium" if p >= 0.5 else "low"


class PhishingDetector:
    def __init__(self, models_dir="models", device="cpu", lime_samples=None):
        d = Path(models_dir)
        # 100 LIME samples keeps a laptop-CPU email scan around 15-20 s; raise it for steadier explanations.
        self.lime_samples = lime_samples or int(os.environ.get("PHISH_LIME_SAMPLES", 100))
        if not (d / URL_MODEL_FILE).exists():
            raise FileNotFoundError(f"URL model not found: {d / URL_MODEL_FILE}. Train it first (notebook 02).")
        self.url = URLDetector(d / URL_MODEL_FILE, device)
        self.email = None
        if (d / EMAIL_MODEL_DIR / "config.json").exists():
            from src.email_model import EmailDetector
            self.email = EmailDetector(d / EMAIL_MODEL_DIR, device)
        self.fusion = FusionModel(d / FUSION_FILE) if (d / FUSION_FILE).exists() else None

    def status(self) -> dict:
        return {"url_model": True, "email_model": self.email is not None, "fusion_model": self.fusion is not None}

    def predict_url(self, url: str) -> dict:
        p = float(self.url.predict_proba([url])[0])
        expl = explain_url(url, self.url)
        f = url_lexical_features(url)
        flags = [name for name, on in (
            ("IP address instead of a domain name", f["has_ip_host"]),
            ("Contains '@' symbol", f["has_at"]),
            ("Link-shortening service", f["is_shortener"]),
            ("Punycode (look-alike characters)", f["has_punycode"]),
            ("Many subdomains", f["num_subdomains"] >= 3),
            ("Suspicious words (login, verify, account ...)", f["suspicious_word_count"] > 0),
        ) if on]
        return {
            "type": "url", "url": url, "normalized": expl["normalized"],
            "prediction": "Phishing" if p >= 0.5 else "Legitimate",
            "phishing_probability": round(p, 4),
            "confidence": round(p if p >= 0.5 else 1 - p, 4),
            "risk_level": risk_level(p),
            "suspicious_segments": expl["segments"] if p >= 0.5 else [],
            "model_input": "host name only" if self.url.encoder.input_mode == "host" else "full URL",
            "lexical_flags": flags,
            "note": DISCLAIMER,
        }

    def explain_email_words(self, text: str) -> list:
        """LIME words for an email (slow on a CPU, so the web page asks for it separately)."""
        if self.email is None:
            raise RuntimeError("Email model not trained yet (notebook 03).")
        return explain_email(clean_email(text), self.email.predict_proba, num_samples=self.lime_samples)

    def predict_email(self, text: str, explain: bool = True) -> dict:
        if self.email is None:
            raise RuntimeError("Email model not trained yet (notebook 03).")
        urls = extract_urls(text)
        url_probs = [float(p) for p in self.url.predict_proba(urls)] if urls else []
        cleaned = clean_email(text)
        p_text = float(self.email.predict_proba([cleaned])[0])
        feats = build_features(p_text, url_probs, text, urls)

        if self.fusion is not None:
            p_final = float(self.fusion.predict_proba([feats])[0])
            threshold, method = self.fusion.threshold, "fusion"
            contributions = self.fusion.contributions(feats)
        else:  # before Phase 8 is done: simple, clearly-labelled fallback
            p_final = max([p_text] + url_probs)
            threshold, method, contributions = 0.5, "fallback (max of email and URL scores)", None

        url_details = []
        for u, p in zip(urls, url_probs):
            item = {"url": u, "phishing_probability": round(p, 4), "risk_level": risk_level(p), "segments": []}
            if p >= 0.5 and len(url_details) < 10:
                ex = explain_url(u, self.url)
                item["normalized"], item["segments"] = ex["normalized"], ex["segments"]
            url_details.append(item)

        words = self.explain_email_words(text) if explain else []
        phishing = p_final >= threshold
        return {
            "type": "email",
            "prediction": "Phishing" if phishing else "Safe",
            "phishing_probability": round(p_final, 4),
            "confidence": round(p_final if phishing else 1 - p_final, 4),
            "risk_level": risk_level(p_final),
            "method": method,
            "email_risk": round(p_text, 4),
            "url_risk": round(max(url_probs), 4) if url_probs else None,
            "urls": url_details,
            "link_mismatches": find_link_mismatches(text),
            "suspicious_words": [w for w in words if w["weight"] > 0],
            "influential_words": words,
            "fusion_inputs": dict(zip(FEATURE_NAMES, [round(v, 4) for v in feats])),
            "fusion_contributions": contributions,
            "note": DISCLAIMER,
        }
