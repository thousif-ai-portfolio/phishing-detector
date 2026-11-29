"""Fusion model: the "judge" that combines both models (Phase 8).

Simple idea: the email model gives one score (how phishy the TEXT looks), the
URL model gives one score per link. A small Logistic Regression learns how much
to trust each score plus a few simple clues, and gives the final answer.

Leakage rule (very important):
The fusion model must be trained on predictions for emails that the email
model NEVER saw in training. We use the VALIDATION split for that, and inside
it we use 5-fold out-of-fold predictions to measure fusion honestly.
The TEST split is only used once, at the very end.
"""
from __future__ import annotations

import math

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.preprocessing import IP_RE, SHORTENERS, clean_email, get_domain, get_host
from src.url_extraction import extract_urls, find_link_mismatches

URGENCY_PHRASES = (
    "urgent", "immediately", "verify your", "suspended", "locked", "act now", "limited time",
    "confirm your", "click here", "password", "within 24 hours", "unusual activity",
    "security alert", "winner", "prize", "reset your", "update your", "expire",
)

FEATURE_NAMES = [
    "p_text", "max_p_url", "mean_p_url", "log_n_urls", "n_suspicious_urls",
    "has_ip_url", "has_shortener", "link_text_mismatch", "urgency_count",
]


def build_features(p_text: float, url_probs, raw_text: str, urls, url_threshold: float = 0.5) -> list[float]:
    url_probs = list(url_probs)
    low = clean_email(raw_text).lower()
    return [
        float(p_text),
        float(max(url_probs)) if url_probs else 0.0,
        float(np.mean(url_probs)) if url_probs else 0.0,
        math.log1p(len(urls)),
        float(sum(p >= url_threshold for p in url_probs)),
        float(any(IP_RE.match(h) or h.startswith("[") for h in map(get_host, urls))),
        float(any(get_domain(u) in SHORTENERS for u in urls)),
        float(len(find_link_mismatches(raw_text)) > 0),
        float(sum(low.count(w) for w in URGENCY_PHRASES)),
    ]


def score_emails(raw_texts, email_detector, url_detector, batch_size=16):
    """Run both models on many emails. Returns (p_text, urls_per_email, url_probs_per_email)."""
    raw_texts = [str(t) for t in raw_texts]
    p_text = email_detector.predict_proba(raw_texts, batch_size=batch_size)
    urls_list = [extract_urls(t) for t in raw_texts]
    flat = [u for urls in urls_list for u in urls]
    flat_p = url_detector.predict_proba(flat) if flat else np.zeros(0)
    probs_list, k = [], 0
    for urls in urls_list:
        probs_list.append(flat_p[k:k + len(urls)].tolist())
        k += len(urls)
    return p_text, urls_list, probs_list


def feature_matrix(p_text, urls_list, probs_list, raw_texts) -> np.ndarray:
    return np.array([build_features(p, pr, t, u) for p, u, pr, t in zip(p_text, urls_list, probs_list, raw_texts)],
                    dtype=np.float32)


def make_fusion_model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))


def out_of_fold(X, y, columns=None, seed=42, folds=5) -> np.ndarray:
    """Honest probabilities: each row is predicted by a model that did not train on it."""
    X = np.asarray(X)[:, columns] if columns is not None else np.asarray(X)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return cross_val_predict(make_fusion_model(), X, y, cv=cv, method="predict_proba")[:, 1]


def train_fusion(X, y, out_path, threshold: float = 0.5, seed: int = 42):
    """Measure fusion with out-of-fold predictions, then fit the final model on all rows and save it."""
    oof = out_of_fold(X, y, seed=seed)
    model = make_fusion_model().fit(X, y)
    joblib.dump({"model": model, "features": FEATURE_NAMES, "threshold": threshold}, out_path)
    return model, oof


def ablation(X, y, seed=42) -> dict:
    """Which inputs matter? Out-of-fold probabilities for several feature subsets."""
    idx = {n: i for i, n in enumerate(FEATURE_NAMES)}
    subsets = {
        "text only (p_text)": [idx["p_text"]],
        "URL only (max_p_url)": [idx["max_p_url"]],
        "text + URL": [idx["p_text"], idx["max_p_url"]],
        "all features (fusion)": list(range(len(FEATURE_NAMES))),
        "all except URL model": [i for n, i in idx.items() if n not in ("max_p_url", "mean_p_url", "n_suspicious_urls")],
        "all except text model": [i for n, i in idx.items() if n != "p_text"],
    }
    return {name: out_of_fold(X, y, cols, seed) for name, cols in subsets.items()}


class FusionModel:
    def __init__(self, path):
        bundle = joblib.load(path)
        if bundle["features"] != FEATURE_NAMES:
            raise ValueError("Fusion model was trained with different features; retrain it.")
        self.model = bundle["model"]
        self.threshold = bundle.get("threshold", 0.5)

    def predict_proba(self, features) -> np.ndarray:
        return self.model.predict_proba(np.asarray(features, dtype=np.float32))[:, 1]

    def contributions(self, features) -> dict:
        """How much each input pushed the decision (coefficient x scaled value)."""
        scaler, lr = self.model[0], self.model[-1]
        z = scaler.transform(np.asarray([features], dtype=np.float32))[0]
        return {n: float(c * v) for n, c, v in zip(FEATURE_NAMES, lr.coef_[0], z)}
