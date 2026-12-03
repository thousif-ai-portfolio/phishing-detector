"""Run the full training + evaluation pipeline on the laptop CPU (no Colab needed).

Stages (run in order; each saves its models to models/ and numbers/plots to results/):
    python scripts\\run_pipeline.py url
    python scripts\\run_pipeline.py email
    python scripts\\run_pipeline.py fusion
    python scripts\\run_pipeline.py extras   (optional: checks on the saved models, no training)

Every number written to results/ comes from running these models on the held-out
test split. Nothing is typed in by hand.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import (compute_metrics, plot_confusion_matrix, plot_roc_curves, results_table,  # noqa: E402
                            save_json, time_inference, url_robustness)

RES, MOD = ROOT / "results", ROOT / "models"
URLS, EMAILS = ROOT / "data/processed/urls", ROOT / "data/processed/emails"
torch.set_num_threads(max(1, torch.get_num_threads()))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def stage_url(args):
    from src.baselines import train_url_baselines
    from src.explainability import explain_url
    from src.url_model import URLDetector, train_url_model

    test = pd.read_csv(URLS / "test.csv")
    y = test["label"].to_numpy()
    results, curves = {}, {}

    log("URL baselines ...")
    b = train_url_baselines(URLS / "train.csv", URLS / "test.csv", MOD / "baselines")
    results.update(b["metrics"])
    curves.update({k: (y, p) for k, p in b["probs"].items()})

    for arch, name, path in [("cnn", "CNN", MOD / "url_cnn.pt"), ("cnn_bilstm", "CNN + BiLSTM", MOD / "url_cnn_bilstm.pt")]:
        if args.skip_train and path.exists():  # re-score the saved model (e.g. after a pre-processing fix)
            hist = torch.load(path, map_location="cpu", weights_only=True)["history"]
            r = {"history": hist, "best_val_auc": max(h["val_auc"] for h in hist)}
            log(f"using saved {name} ({len(hist)} epochs)")
        else:
            log(f"training {name} ...")
            r = train_url_model(URLS / "train.csv", URLS / "val.csv", path, arch=arch, epochs=args.url_epochs,
                                batch_size=512, max_len=64, patience=2, device="cpu", input_mode="host", log=log)
        save_json(r["history"], RES / f"url_history_{arch}.json")
        det = URLDetector(path)
        p = det.predict_proba(test["url"].tolist())
        m = compute_metrics(y, p)
        m["ms_per_item"] = time_inference(det.predict_proba, test["url"].tolist(), n_samples=300)
        m["best_val_auc"] = r["best_val_auc"]
        results[name], curves[name] = m, (y, p)
        plot_confusion_matrix(m["confusion_matrix"], f"URL - {name}", RES / f"cm_url_{arch}.png")
        log(f"{name}: test F1={m['f1']:.4f} AUC={m['roc_auc']:.4f}")

    table = results_table(results)
    table.to_csv(RES / "url_results.csv")
    save_json(results, RES / "url_results.json")
    plot_roc_curves(curves, RES / "roc_url.png", "URL models - ROC (test split)")
    print(table.to_string())

    best = URLDetector(MOD / "url_cnn_bilstm.pt")
    phish = test[test.label == 1]["url"].sample(min(2000, int((test.label == 1).sum())), random_state=42)
    rob = url_robustness(best.predict_proba, phish)
    rob.to_csv(RES / "url_robustness.csv", index=False)
    print(rob.to_string())
    examples = []
    for u in test[test.label == 1]["url"].sample(8, random_state=1):
        ex = explain_url(u, best)
        examples.append({"url": u, "probability": ex["probability"], "segments": [s["text"] for s in ex["segments"]]})
    save_json(examples, RES / "url_explanations.json")
    log("URL stage done")


def stage_email(args):
    from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: F401  (used via pipeline)

    from src.baselines import train_email_baseline
    from src.email_model import EmailDetector, train_email_model
    from src.explainability import explain_email

    test = pd.read_csv(EMAILS / "test.csv")
    y = test["label"].to_numpy()
    texts = test["text"].fillna("").astype(str).tolist()
    results, curves = {}, {}

    log("email baseline ...")
    b = train_email_baseline(EMAILS / "train.csv", EMAILS / "test.csv", MOD / "baselines")
    results.update(b["metrics"])
    curves.update({k: (y, p) for k, p in b["probs"].items()})

    # Shortcut check: what words does the simple model rely on? (reveals dataset artifacts)
    import joblib
    pipe = joblib.load(MOD / "baselines" / "email_lr_tfidf_words.joblib")
    vec, lr = pipe[0], pipe[-1]
    names = np.array(vec.get_feature_names_out())
    order = np.argsort(lr.coef_[0])
    pd.DataFrame({"phishing_words": names[order[::-1][:30]], "legitimate_words": names[order[:30]]}).to_csv(
        RES / "email_baseline_top_words.csv", index=False)

    if args.skip_train:  # evaluate the checkpoint that training already saved (best epoch so far)
        cfg = json.loads((MOD / "distilbert_email" / "training_config.json").read_text())
        r = {"history": cfg["history"], "best_val_auc": max(h["val_auc"] for h in cfg["history"])}
        log(f"using saved DistilBERT checkpoint ({len(cfg['history'])} epoch(s) completed)")
    else:
        log("fine-tuning DistilBERT on CPU ...")
        r = train_email_model(EMAILS / "train.csv", EMAILS / "val.csv", MOD / "distilbert_email",
                              epochs=args.email_epochs, batch_size=16, lr=2e-5, max_len=args.max_len, device="cpu",
                              log=log)
    save_json(r["history"], RES / "email_history_distilbert.json")
    det = EmailDetector(MOD / "distilbert_email")
    p = det.predict_proba(texts, batch_size=32)
    m = compute_metrics(y, p)
    m["ms_per_item"] = time_inference(det.predict_proba, texts, n_samples=20)
    m["best_val_auc"] = r["best_val_auc"]
    m["epochs_completed"] = len(r["history"])
    results["DistilBERT"], curves["DistilBERT"] = m, (y, p)
    plot_confusion_matrix(m["confusion_matrix"], "Email - DistilBERT", RES / "cm_email_distilbert.png")
    np.save(RES / "email_test_probs.npy", p)

    per_source = {s: compute_metrics(g["label"], p[g.index]) for s, g in test.reset_index(drop=True).groupby("source")}
    save_json(per_source, RES / "email_per_source.json")

    table = results_table(results)
    table.to_csv(RES / "email_results.csv")
    save_json(results, RES / "email_results.json")
    plot_roc_curves(curves, RES / "roc_email.png", "Email models - ROC (test split)")
    print(table.to_string())

    sample = test[test.label == 1]["text"].iloc[0]
    save_json({"text": sample[:1500], "lime": explain_email(sample, det.predict_proba, num_samples=200)},
              RES / "email_lime_example.json")
    log("email stage done")


def stage_fusion(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.email_model import EmailDetector
    from src.fusion import FEATURE_NAMES, FusionModel, ablation, feature_matrix, score_emails, train_fusion
    from src.preprocessing import normalize_url
    from src.url_model import URLDetector

    url_det, email_det = URLDetector(MOD / "url_cnn_bilstm.pt"), EmailDetector(MOD / "distilbert_email")
    val, test = pd.read_csv(EMAILS / "val.csv"), pd.read_csv(EMAILS / "test.csv")

    def feats(df):
        raw = df["text_raw"].fillna("").astype(str).tolist()
        p, urls, probs = score_emails(raw, email_det, url_det, batch_size=32)
        return feature_matrix(p, urls, probs, raw), urls

    log("scoring validation and test emails ...")
    X_val, urls_val = feats(val)
    X_test, urls_test = feats(test)
    y_val, y_test = val["label"].to_numpy(), test["label"].to_numpy()

    url_train = set(pd.read_csv(URLS / "train.csv")["url_norm"])
    email_hosts = {normalize_url(u).split("/")[0] for us in urls_val + urls_test for u in us}
    checks = {"email_hosts_total": len(email_hosts), "email_hosts_in_url_training_set": len(email_hosts & url_train),
              "val_emails_with_urls": float((X_val[:, 3] > 0).mean()), "test_emails_with_urls": float((X_test[:, 3] > 0).mean())}

    _, oof = train_fusion(X_val, y_val, MOD / "fusion.joblib")
    fm = FusionModel(MOD / "fusion.joblib")
    idx = {n: i for i, n in enumerate(FEATURE_NAMES)}
    probs = {"Email only (DistilBERT)": X_test[:, idx["p_text"]],
             "URL only (max URL score)": X_test[:, idx["max_p_url"]],
             "Fusion (LR)": fm.predict_proba(X_test)}
    final = {k: compute_metrics(y_test, p) for k, p in probs.items()}
    has_url = X_test[:, idx["log_n_urls"]] > 0
    final.update({f"{k} [emails with URLs]": compute_metrics(y_test[has_url], p[has_url]) for k, p in probs.items()})
    final["Fusion (LR) out-of-fold on validation"] = compute_metrics(y_val, oof)
    table = results_table(final)
    table.to_csv(RES / "fusion_results.csv")
    save_json({"results": final, "checks": checks}, RES / "fusion_results.json")
    plot_confusion_matrix(final["Fusion (LR)"]["confusion_matrix"], "Fusion (test)", RES / "cm_fusion.png")
    plot_roc_curves({k: (y_test, p) for k, p in probs.items()}, RES / "roc_fusion.png", "Email + URL fusion - ROC (test)")
    print(table.to_string())
    print(json.dumps(checks, indent=2))

    abl = results_table({k: compute_metrics(y_val, p) for k, p in ablation(X_val, y_val).items()})
    abl.to_csv(RES / "fusion_ablation.csv")
    print(abl.to_string())

    coef = pd.Series(fm.model[-1].coef_[0], index=FEATURE_NAMES).sort_values()
    coef.to_csv(RES / "fusion_weights.csv")
    ax = coef.plot.barh(title="Fusion weights (standardised features)", figsize=(6, 3.5))
    plt.tight_layout()
    plt.savefig(RES / "fusion_weights.png", dpi=200)
    plt.close()
    log("fusion stage done")


def stage_extras(args):
    """Extra checks on the saved models (no training): validation-tuned thresholds, model averaging,
    fusion feature subsets chosen on validation, and 95% bootstrap confidence intervals on test."""
    import joblib

    from src.email_model import EmailDetector
    from src.evaluation import best_f1_threshold, bootstrap_ci
    from src.fusion import FEATURE_NAMES, ablation, feature_matrix, make_fusion_model, score_emails
    from src.url_model import URLDetector

    # ---- URL: threshold tuned on validation, and averaging models
    val, test = pd.read_csv(URLS / "val.csv"), pd.read_csv(URLS / "test.csv")
    yv, yt = val["label"].to_numpy(), test["label"].to_numpy()
    log("scoring URL models on validation and test ...")
    p = {}
    for name, path in [("CNN", "url_cnn.pt"), ("CNN + BiLSTM", "url_cnn_bilstm.pt")]:
        det = URLDetector(MOD / path)
        p[name] = (det.predict_proba(val["url"].tolist()), det.predict_proba(test["url"].tolist()))
    lr = joblib.load(MOD / "baselines" / "url_lr_tfidf_char_35.joblib")
    p["LR (TF-IDF char 3-5)"] = tuple(lr.predict_proba(d["url_norm"].tolist())[:, 1] for d in (val, test))
    avg = lambda *ks: tuple(np.mean([p[k][i] for k in ks], axis=0) for i in (0, 1))  # noqa: E731
    p["Average: CNN + BiLSTM, TF-IDF LR"] = avg("CNN + BiLSTM", "LR (TF-IDF char 3-5)")
    p["Average: all three"] = avg("CNN", "CNN + BiLSTM", "LR (TF-IDF char 3-5)")
    rows, val_auc = {}, []
    for k, (pv, pt) in p.items():
        t = best_f1_threshold(yv, pv)
        rows[f"{k} @ 0.5"] = compute_metrics(yt, pt)
        rows[f"{k} @ {t:.2f} (tuned on val)"] = compute_metrics(yt, pt, t)
        val_auc += [round(compute_metrics(yv, pv)["roc_auc"], 4)] * 2
    table = results_table(rows)
    table.insert(0, "val_roc_auc", val_auc)
    table.to_csv(RES / "url_threshold_ensemble.csv")
    print(table.to_string())
    log("URL bootstrap ...")
    ci = bootstrap_ci(yt, {k: v[1] for k, v in p.items()}, reference="CNN + BiLSTM", n_boot=args.n_boot)
    ci.to_csv(RES / "url_ci.csv", index=False)

    # ---- Email: is DistilBERT really different from the TF-IDF baseline?
    etest = pd.read_csv(EMAILS / "test.csv")
    ye = etest["label"].to_numpy()
    eb = joblib.load(MOD / "baselines" / "email_lr_tfidf_words.joblib")
    eprobs = {"LR (TF-IDF words)": eb.predict_proba(etest["text"].fillna("").tolist())[:, 1],
              "DistilBERT": np.load(RES / "email_test_probs.npy")}

    # ---- Fusion: pick the feature subset on VALIDATION (out-of-fold PR-AUC), then test once
    log("scoring validation and test emails for fusion ...")
    url_det, email_det = URLDetector(MOD / "url_cnn_bilstm.pt"), EmailDetector(MOD / "distilbert_email")
    eval_ = pd.read_csv(EMAILS / "val.csv")
    X = {}
    for s, df in (("val", eval_), ("test", etest)):
        raw = df["text_raw"].fillna("").astype(str).tolist()
        X[s] = feature_matrix(*score_emails(raw, email_det, url_det, batch_size=32), raw)
    yev = eval_["label"].to_numpy()
    idx = {n: i for i, n in enumerate(FEATURE_NAMES)}
    subsets = {
        "text only (p_text)": [idx["p_text"]],
        "text + URL": [idx["p_text"], idx["max_p_url"]],
        "all features (fusion)": list(range(len(FEATURE_NAMES))),
        "all except URL model": [i for n, i in idx.items() if n not in ("max_p_url", "mean_p_url", "n_suspicious_urls")],
    }
    oof = ablation(X["val"], yev)
    rows = {}
    for k, cols in subsets.items():
        model = make_fusion_model().fit(X["val"][:, cols], yev)
        pt = model.predict_proba(X["test"][:, cols])[:, 1]
        rows[k] = compute_metrics(ye, pt)
        rows[k]["val_oof_pr_auc"] = compute_metrics(yev, oof[k])["pr_auc"]
        eprobs[f"Fusion: {k}"] = pt
    table = results_table(rows)
    table.insert(0, "val_oof_pr_auc", [round(r["val_oof_pr_auc"], 4) for r in rows.values()])
    table.to_csv(RES / "fusion_subsets_test.csv")
    print(table.to_string())
    print("chosen on validation (highest out-of-fold PR-AUC):", table["val_oof_pr_auc"].idxmax())
    log("email bootstrap ...")
    ci = bootstrap_ci(ye, eprobs, metrics=("accuracy", "f1", "roc_auc", "tpr_at_fpr_1pct", "tpr_at_fpr_0.1pct"),
                      reference="DistilBERT", n_boot=args.n_boot)
    ci.to_csv(RES / "email_ci.csv", index=False)
    print(ci.to_string())
    log("extras stage done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["url", "email", "fusion", "extras"])
    ap.add_argument("--url-epochs", type=int, default=5)
    ap.add_argument("--email-epochs", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--n-boot", type=int, default=1000, help="extras: bootstrap resamples")
    ap.add_argument("--skip-train", action="store_true",
                    help="url/email: evaluate the already-saved models instead of training again")
    a = ap.parse_args()
    RES.mkdir(exist_ok=True)
    MOD.mkdir(exist_ok=True)
    {"url": stage_url, "email": stage_email, "fusion": stage_fusion, "extras": stage_extras}[a.stage](a)
