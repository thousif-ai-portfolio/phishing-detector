"""Metrics, timing, plots and robustness tests (Phase 12).

Every number in the report must come from these functions run on real data.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
)


def tpr_at_fpr(y_true, y_prob, max_fpr: float) -> float:
    """How many phishing items we catch while wrongly flagging at most max_fpr of safe items."""
    if len(set(y_true)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    ok = fpr <= max_fpr
    return float(tpr[ok].max()) if ok.any() else 0.0


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    both = len(set(y_true)) == 2
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if both else float("nan"),
        "pr_auc": float(average_precision_score(y_true, y_prob)) if both else float("nan"),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else float("nan"),
        "tpr_at_fpr_1pct": tpr_at_fpr(y_true, y_prob, 0.01),
        "tpr_at_fpr_0.1pct": tpr_at_fpr(y_true, y_prob, 0.001),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "threshold": threshold,
    }


def time_inference(predict_fn, inputs, n_samples: int = 500, batch_size: int = 1) -> float:
    """Average milliseconds per input (batch_size=1 mimics one web request)."""
    items = list(inputs)[:n_samples]
    if not items:
        return float("nan")
    predict_fn(items[:batch_size])  # warm-up
    start = time.perf_counter()
    for i in range(0, len(items), batch_size):
        predict_fn(items[i:i + batch_size])
    return (time.perf_counter() - start) * 1000 / len(items)


def best_f1_threshold(y_true, y_prob) -> float:
    """Threshold (0.05 to 0.95) with the best F1. Pick it on VALIDATION data, never on test."""
    ts = np.round(np.arange(0.05, 0.96, 0.01), 2)
    y_true, y_prob = np.asarray(y_true).astype(int), np.asarray(y_prob, dtype=float)
    return float(ts[int(np.argmax([f1_score(y_true, y_prob >= t, zero_division=0) for t in ts]))])


def bootstrap_ci(y_true, probs: dict, metrics=("accuracy", "f1", "roc_auc", "tpr_at_fpr_1pct"),
                 reference: str | None = None, n_boot: int = 1000, seed: int = 42) -> pd.DataFrame:
    """95% confidence intervals by resampling the test set (the same resamples for every model).

    With a small test set, a 0.1-point gap between two models is often just luck; this shows it.
    If `reference` is given, it also gives the interval of (model - reference) for each metric:
    if that interval contains 0, the two models are not clearly different.
    """
    y = np.asarray(y_true).astype(int)
    rng = np.random.default_rng(seed)
    point = {k: compute_metrics(y, p) for k, p in probs.items()}
    samples = {k: {m: [] for m in metrics} for k in probs}
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) < 2:
            continue
        for k, p in probs.items():
            r = compute_metrics(y[i], np.asarray(p)[i])
            for m in metrics:
                samples[k][m].append(r[m])
    rows = []
    for k in probs:
        for m in metrics:
            s = np.array(samples[k][m])
            row = {"model": k, "metric": m, "value": point[k][m],
                   "ci_low": np.percentile(s, 2.5), "ci_high": np.percentile(s, 97.5)}
            if reference and k != reference:
                d = s - np.array(samples[reference][m])
                row.update({"diff_vs_ref": point[k][m] - point[reference][m],
                            "diff_ci_low": np.percentile(d, 2.5), "diff_ci_high": np.percentile(d, 97.5)})
            rows.append(row)
    return pd.DataFrame(rows).round(4)


def results_table(results: dict) -> pd.DataFrame:
    """{model_name: metrics_dict} -> neat comparison table."""
    cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "fpr",
            "tpr_at_fpr_1pct", "tpr_at_fpr_0.1pct", "ms_per_item"]
    rows = {name: {c: m.get(c, np.nan) for c in cols} for name, m in results.items()}
    return pd.DataFrame(rows).T.round(4)


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2))


def plot_confusion_matrix(cm, title: str, path: str, labels=("Legitimate", "Phishing")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_roc_curves(curves: dict, path: str, title: str = "ROC curves"):
    """curves = {model_name: (y_true, y_prob)}"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4.5))
    for name, (y, p) in curves.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------ robustness
_HOMOGLYPHS = str.maketrans({"o": "0", "l": "1", "i": "1", "e": "3", "a": "4"})


def _swap_host(url: str, fn) -> str:
    scheme, sep, rest = url.partition("://")
    if not sep:
        scheme, rest = "", url
    host, slash, path = rest.partition("/")
    new = fn(host) + slash + path
    return f"{scheme}://{new}" if sep else new


URL_PERTURBATIONS = {
    "add_https": lambda u: u if "://" in u else "https://" + u,
    "add_www": lambda u: _swap_host(u, lambda h: h if h.startswith("www.") else "www." + h),
    "uppercase_host": lambda u: _swap_host(u, str.upper),
    "homoglyph_host": lambda u: _swap_host(u, lambda h: h.translate(_HOMOGLYPHS)),
    "append_benign_path": lambda u: u.rstrip("/") + "/index.html",
    "insert_hyphen": lambda u: _swap_host(u, lambda h: h.replace(".", "-secure.", 1)),
}


def url_robustness(predict_fn, phishing_urls, threshold: float = 0.5) -> pd.DataFrame:
    """Detection rate on phishing URLs before and after simple attacker tricks."""
    urls = list(phishing_urls)
    rows = [{"perturbation": "none", "detection_rate": float((predict_fn(urls) >= threshold).mean())}]
    for name, fn in URL_PERTURBATIONS.items():
        changed = [fn(u) for u in urls]
        rows.append({"perturbation": name, "detection_rate": float((predict_fn(changed) >= threshold).mean())})
    return pd.DataFrame(rows)
