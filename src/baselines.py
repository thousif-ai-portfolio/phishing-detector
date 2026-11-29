"""Classical machine-learning baselines (Phases 2 and 5).

Simple idea: before building a fancy deep model, build simple ones. If the deep
model cannot beat these, it is not worth its complexity. Examiners always ask
"what did you compare against?" - this file is the answer.

URL baselines:  Logistic Regression and Random Forest on hand-made lexical
                features, and Logistic Regression on TF-IDF character n-grams.
Email baseline: TF-IDF word n-grams + Logistic Regression.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.evaluation import compute_metrics, time_inference
from src.preprocessing import lexical_matrix


def _lexical_fn(urls):
    return lexical_matrix(list(urls))


def _lexical():
    # A named function (not a lambda) so the saved model can be loaded again with joblib.
    return FunctionTransformer(_lexical_fn, validate=False)


def url_baseline_models(seed: int = 42) -> dict:
    return {
        "LR (lexical)": make_pipeline(_lexical(), StandardScaler(),
                                      LogisticRegression(max_iter=2000, class_weight="balanced")),
        "RF (lexical)": make_pipeline(_lexical(), RandomForestClassifier(
            n_estimators=200, n_jobs=-1, class_weight="balanced_subsample", random_state=seed)),
        "LR (TF-IDF char 3-5)": make_pipeline(
            TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3, max_features=200_000, sublinear_tf=True),
            LogisticRegression(max_iter=2000, class_weight="balanced")),
    }


def _fit_eval(models: dict, X_train, y_train, X_test, y_test, out_dir, prefix) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results, probs = {}, {}
    for name, model in models.items():
        print(f"training {name} ...")
        model.fit(X_train, y_train)
        p = model.predict_proba(X_test)[:, 1]
        m = compute_metrics(y_test, p)
        m["ms_per_item"] = time_inference(lambda xs: model.predict_proba(xs), X_test)
        results[name], probs[name] = m, p
        safe = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "")
        joblib.dump(model, out / f"{prefix}_{safe}.joblib")
    return {"metrics": results, "probs": probs}


def train_url_baselines(train_csv, test_csv, out_dir="models/baselines", seed=42) -> dict:
    tr, te = pd.read_csv(train_csv), pd.read_csv(test_csv)
    # The models see the normalized URL - the same input the deep model sees.
    return _fit_eval(url_baseline_models(seed), tr["url_norm"].tolist(), tr["label"].to_numpy(),
                     te["url_norm"].tolist(), te["label"].to_numpy(), out_dir, "url")


def train_email_baseline(train_csv, test_csv, out_dir="models/baselines") -> dict:
    tr, te = pd.read_csv(train_csv), pd.read_csv(test_csv)
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True, stop_words="english"),
        LogisticRegression(max_iter=2000, class_weight="balanced"))
    return _fit_eval({"LR (TF-IDF words)": model}, tr["text"].fillna("").tolist(), tr["label"].to_numpy(),
                     te["text"].fillna("").tolist(), te["label"].to_numpy(), out_dir, "email")
