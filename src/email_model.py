"""Email detection with DistilBERT (Phase 6).

Simple idea: DistilBERT is a language model that has already read a huge
amount of English text, so it already "understands" sentences. We FINE-TUNE
it: we show it labelled phishing and legitimate emails, and it adjusts itself
a little to learn this one new skill.

- Tokenizing: the text is cut into word pieces ("verify", "##ing") and each
  piece becomes a number DistilBERT knows.
- max_len=256: only the first 256 pieces are read (most phishing signals are
  near the start; longer means slower and more GPU memory).
- Learning rate 2e-5: very small steps, so we do not destroy what it already knows.

Train this in Google Colab with a GPU (Runtime -> Change runtime type -> T4 GPU):
    python -m src.email_model --train data/processed/emails/train.csv --val data/processed/emails/val.csv \
        --out models/distilbert_email
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, roc_auc_score

from src.preprocessing import clean_email

MODEL_NAME = "distilbert-base-uncased"


def _set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def _predict(model, tokenizer, texts, device, max_len, batch_size=32) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(texts), batch_size):
        batch = tokenizer(texts[i:i + batch_size], truncation=True, max_length=max_len,
                          padding=True, return_tensors="pt").to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(**batch).logits
        out.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def train_email_model(train_csv, val_csv, out_dir, epochs=3, batch_size=16, lr=2e-5, max_len=256,
                      warmup_ratio=0.1, seed=42, device=None, max_train_rows=None, log=print) -> dict:
    """Fine-tune DistilBERT; save the best epoch (by validation ROC-AUC) to out_dir."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    _set_seed(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tr = pd.read_csv(train_csv)
    if max_train_rows and len(tr) > max_train_rows:
        tr = tr.sample(n=max_train_rows, random_state=seed)
    va = pd.read_csv(val_csv)
    tr_texts, tr_y = tr["text"].fillna("").astype(str).tolist(), tr["label"].to_numpy(int)
    va_texts, va_y = va["text"].fillna("").astype(str).tolist(), va["label"].to_numpy(int)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(device)

    # Class weights: if there are fewer phishing emails, mistakes on them cost more.
    counts = np.bincount(tr_y, minlength=2)
    weights = torch.tensor(len(tr_y) / (2 * np.maximum(counts, 1)), dtype=torch.float, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(tr_texts) + batch_size - 1) // batch_size)
    sched = get_linear_schedule_with_warmup(opt, int(warmup_ratio * steps), steps)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = np.random.default_rng(seed)

    out = Path(out_dir)
    best_auc, history = -1.0, []
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(tr_texts))
        t0, total = time.time(), 0.0
        for step, i in enumerate(range(0, len(order), batch_size), 1):
            idx = order[i:i + batch_size]
            batch = tokenizer([tr_texts[j] for j in idx], truncation=True, max_length=max_len,
                              padding=True, return_tensors="pt").to(device)
            y = torch.tensor(tr_y[idx], device=device)
            opt.zero_grad()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(idx)
            if step % 20 == 0:
                log(f"  epoch {epoch} step {step}: loss={loss.item():.4f}")
        p = _predict(model, tokenizer, va_texts, device, max_len)
        auc = float(roc_auc_score(va_y, p))
        f1 = float(f1_score(va_y, (p >= 0.5).astype(int)))
        history.append({"epoch": epoch, "train_loss": total / len(tr_texts), "val_auc": auc, "val_f1": f1,
                        "seconds": round(time.time() - t0, 1)})
        log(f"epoch {epoch}: train_loss={history[-1]['train_loss']:.4f} val_auc={auc:.4f} val_f1={f1:.4f}")
        if auc > best_auc:
            best_auc = auc
            out.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(out)
            tokenizer.save_pretrained(out)
            (out / "training_config.json").write_text(json.dumps(
                {"base_model": MODEL_NAME, "max_len": max_len, "lr": lr, "batch_size": batch_size,
                 "epochs": epochs, "seed": seed, "history": history}, indent=2))
    return {"best_val_auc": best_auc, "history": history, "path": str(out)}


class EmailDetector:
    """Loads the fine-tuned DistilBERT and gives phishing probabilities."""

    def __init__(self, model_dir, device="cpu", max_len=None):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model_dir = Path(model_dir)
        if not (model_dir / "config.json").exists():
            raise FileNotFoundError(f"No DistilBERT model found in {model_dir}")
        cfg_file = model_dir / "training_config.json"
        cfg = json.loads(cfg_file.read_text()) if cfg_file.exists() else {}
        self.max_len = max_len or cfg.get("max_len", 256)
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()

    def predict_proba(self, texts, batch_size=16) -> np.ndarray:
        texts = [clean_email(t) for t in texts]
        return _predict(self.model, self.tokenizer, texts, self.device, self.max_len, batch_size)


def main():
    ap = argparse.ArgumentParser(description="Fine-tune DistilBERT on emails")
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-train-rows", type=int)
    a = ap.parse_args()
    r = train_email_model(a.train, a.val, a.out, a.epochs, a.batch_size, a.lr, a.max_len,
                          seed=a.seed, max_train_rows=a.max_train_rows)
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
