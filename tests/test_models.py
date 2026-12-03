"""Pipeline tests on tiny SYNTHETIC data.

These only prove the code runs end to end. The numbers here mean nothing and
must never be reported as results.
"""
import numpy as np
import pandas as pd
import pytest
import torch

from src.baselines import train_url_baselines
from src.evaluation import best_f1_threshold, bootstrap_ci, compute_metrics, url_robustness
from src.explainability import explain_url
from src.fusion import FEATURE_NAMES, FusionModel, ablation, build_features, train_fusion
from src.url_model import CharEncoder, URLClassifier, URLDetector, train_url_model


def _synthetic_urls(n=200, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        rows.append({"url": f"https://shop{i}.com/products/{rng.integers(1000)}", "label": 0})
        rows.append({"url": f"http://secure-login-{i}.xyz/verify/account@{rng.integers(1000)}", "label": 1})
    df = pd.DataFrame(rows)
    df["url_norm"] = df["url"]
    return df


def test_encoder_shape_and_padding():
    enc = CharEncoder(max_len=20)
    x = enc.encode_batch(["http://abc.com", "é" * 30])
    assert x.shape == (2, 20) and x.dtype == np.uint8
    assert x[0, len("abc.com"):].sum() == 0  # scheme removed, rest is padding


def test_host_mode_keeps_right_end_of_long_hosts():
    enc = CharEncoder(max_len=20, input_mode="host")
    assert enc.prepare("http://" + "a" * 100 + ".evil.ru/login") == "a" * 12 + ".evil.ru"
    assert enc.prepare("https://www.Example.com/path") == "example.com"


@pytest.mark.parametrize("use_lstm", [True, False])
def test_model_forward(use_lstm):
    m = URLClassifier(use_lstm=use_lstm)
    x = torch.randint(0, 97, (4, 50))
    x[1] = 0  # fully padded row must not crash
    out = m(x)
    assert out.shape == (4,) and torch.isfinite(out).all()


def test_train_save_load_predict_explain(tmp_path):
    df = _synthetic_urls()
    df.sample(frac=1, random_state=0).iloc[:300].to_csv(tmp_path / "train.csv", index=False)
    df.iloc[300:].to_csv(tmp_path / "val.csv", index=False)
    out = tmp_path / "url.pt"
    r = train_url_model(tmp_path / "train.csv", tmp_path / "val.csv", out, epochs=2, batch_size=32,
                        max_len=64, device="cpu", log=lambda *_: None)
    assert out.exists() and len(r["history"]) >= 1
    det = URLDetector(out)
    p = det.predict_proba(["http://secure-login-1.xyz/verify", "shop1.com/products/1"])
    assert p.shape == (2,) and ((p >= 0) & (p <= 1)).all()
    ex = explain_url("http://secure-login-1.xyz/verify", det)
    assert len(ex["char_importance"]) == len(ex["normalized"])
    for u in ("http://☃☃☃-login-verify.xyz/a", "http://pаypal-secure.com/x", "例子.测试/路径/" + "é" * 80):
        ex = explain_url(u, det)  # non-ASCII: highlights must stay on real characters
        assert len(ex["char_importance"]) == len(ex["normalized"])
        for g in ex["segments"]:
            assert 0 <= g["start"] < g["end"] <= len(ex["normalized"])
            assert ex["normalized"][g["start"]:g["end"]] == g["text"]
    rob = url_robustness(det.predict_proba, ["http://secure-login-9.xyz/verify"])
    assert len(rob) == 7


def test_url_baselines_run(tmp_path):
    df = _synthetic_urls(100).sample(frac=1, random_state=0)  # shuffle so both classes are in each half
    df.iloc[::2].to_csv(tmp_path / "train.csv", index=False)
    df.iloc[1::2].to_csv(tmp_path / "test.csv", index=False)
    r = train_url_baselines(tmp_path / "train.csv", tmp_path / "test.csv", tmp_path / "b")
    assert set(r["metrics"]) == {"LR (lexical)", "RF (lexical)", "LR (TF-IDF char 3-5)"}
    assert len(list((tmp_path / "b").glob("*.joblib"))) == 3


def test_metrics():
    m = compute_metrics([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9])
    assert m["confusion_matrix"] == [[1, 1], [1, 1]] and m["fpr"] == 0.5


def test_threshold_and_bootstrap():
    y = np.array([0] * 50 + [1] * 50)
    good = np.r_[np.linspace(0, 0.4, 50), np.linspace(0.6, 1, 50)]
    assert 0.4 <= best_f1_threshold(y, good) <= 0.6
    ci = bootstrap_ci(y, {"good": good, "random": np.random.default_rng(0).random(100)},
                      metrics=("accuracy",), reference="random", n_boot=50)
    g = ci[ci.model == "good"].iloc[0]
    assert g["value"] == 1.0 and g["ci_low"] <= g["value"] <= g["ci_high"] and g["diff_ci_low"] > 0


def test_fusion_features_and_training(tmp_path):
    f = build_features(0.9, [0.2, 0.95], '<a href="http://1.2.3.4/x">www.bank.com</a> urgent: verify your account',
                       ["http://1.2.3.4/x", "bit.ly/a"])
    feats = dict(zip(FEATURE_NAMES, f))
    assert feats["max_p_url"] == 0.95 and feats["has_ip_url"] == 1 and feats["has_shortener"] == 1
    assert feats["link_text_mismatch"] == 1 and feats["urgency_count"] >= 2
    assert build_features(0.1, [], "hello", [])[1] == 0.0

    rng = np.random.default_rng(0)
    y = np.array([0, 1] * 50)
    X = rng.random((100, len(FEATURE_NAMES))) + y[:, None] * 0.5
    _, oof = train_fusion(X, y, tmp_path / "fusion.joblib")
    assert oof.shape == (100,)
    fm = FusionModel(tmp_path / "fusion.joblib")
    assert fm.predict_proba(X[:3]).shape == (3,)
    assert set(fm.contributions(X[0])) == set(FEATURE_NAMES)
    assert len(ablation(X, y)) == 6
