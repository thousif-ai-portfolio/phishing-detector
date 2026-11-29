"""URL detection with deep learning: CNN and CNN + BiLSTM (Phase 3).

Simple idea, step by step:
1. Character encoding: every character of the URL becomes a number
   ("a" -> 12, "." -> 75 ...). The computer can only do maths on numbers.
2. Character embedding: each number becomes a small list of 64 numbers that
   the model LEARNS, so similar characters end up with similar lists.
3. CNN: small "windows" (3, 5 and 7 characters wide) slide over the URL and
   learn to spot short suspicious patterns such as "-login", "@", ".xyz".
4. BiLSTM: reads the pattern sequence left-to-right AND right-to-left, so it
   understands ORDER (e.g. "paypal.com.evil.ru" vs "evil.ru/paypal").
5. Fully connected layers + sigmoid: squeeze everything into ONE number
   between 0 and 1 = probability that the URL is phishing.

Train (in Colab, from the project root):
    python -m src.url_model --train data/processed/urls/train.csv --val data/processed/urls/val.csv \
        --out models/url_cnn_bilstm.pt --arch cnn_bilstm
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import string
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from src.preprocessing import get_host, normalize_url

PAD, UNK = 0, 1
CHARS = string.printable[:95]  # digits, letters, punctuation and space


class CharEncoder:
    """Turns a URL into a fixed-length row of numbers (one number per character).

    input_mode="url":  the model reads the whole normalized URL.
    input_mode="host": the model reads only the host name (e.g. login.paypal.com).
        Used when the legitimate training URLs have no paths (PhiUSIIL), so the model
        cannot cheat by learning "has a path = phishing".
    """

    def __init__(self, max_len: int = 200, input_mode: str = "url"):
        if input_mode not in ("url", "host"):
            raise ValueError("input_mode must be 'url' or 'host'")
        self.max_len = max_len
        self.input_mode = input_mode
        self.vocab_size = len(CHARS) + 2
        self.lut = np.full(256, UNK, dtype=np.uint8)  # byte -> id; non-ASCII bytes -> UNK
        for i, c in enumerate(CHARS):
            self.lut[ord(c)] = i + 2

    def encode_text(self, s: str) -> np.ndarray:
        ids = np.zeros(self.max_len, dtype=np.uint8)
        b = np.frombuffer(s.encode("utf-8")[: self.max_len], dtype=np.uint8)
        ids[: len(b)] = self.lut[b]
        return ids

    def prepare(self, url: str) -> str:
        if self.input_mode == "host":
            host = get_host(url)
            # Keep the RIGHT end of very long hosts: the real domain (e.g. ".evil.ru") is at the end,
            # and attackers pad the left with fake subdomains.
            return host[-self.max_len:] if len(host) > self.max_len else host
        return normalize_url(url)

    def encode_batch(self, urls) -> np.ndarray:
        return np.stack([self.encode_text(self.prepare(u)) for u in urls]) if len(urls) else \
            np.zeros((0, self.max_len), dtype=np.uint8)


class URLClassifier(nn.Module):
    """Embedding -> parallel CNNs -> (optional) BiLSTM -> max-pool -> dense -> 1 logit."""

    def __init__(self, vocab_size=97, emb_dim=64, conv_channels=128, kernel_sizes=(3, 5, 7),
                 lstm_hidden=128, use_lstm=True, dropout=0.4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.convs = nn.ModuleList(nn.Conv1d(emb_dim, conv_channels, k, padding=k // 2) for k in kernel_sizes)
        conv_out = conv_channels * len(kernel_sizes)
        if use_lstm:
            self.lstm = nn.LSTM(conv_out, lstm_hidden, batch_first=True, bidirectional=True)
            feat = 2 * lstm_hidden
        else:
            self.lstm = None
            feat = conv_out
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):  # x: (batch, length) of character ids
        mask = x != PAD
        mask[:, 0] = True  # never an all-empty row
        e = self.embedding(x).transpose(1, 2)  # (B, emb, L)
        h = torch.cat([F.relu(conv(e)) for conv in self.convs], dim=1).transpose(1, 2)  # (B, L, C)
        if self.lstm is not None:
            h, _ = self.lstm(h)
        h = h.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(dim=1).values  # ignore padding
        return self.head(h).squeeze(-1)  # logit; sigmoid(logit) = probability


def _model_kwargs(cfg: dict) -> dict:
    return {k: v for k, v in cfg.items() if k not in ("arch", "max_len", "input_mode")}


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def _predict_ids(model, ids: np.ndarray, device, batch_size=1024, logits=False) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(ids), batch_size):
        x = torch.from_numpy(ids[i:i + batch_size]).long().to(device)
        z = model(x).float()
        out.append((z if logits else torch.sigmoid(z)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def train_url_model(train_csv, val_csv, out_path, arch="cnn_bilstm", epochs=8, batch_size=256, lr=1e-3,
                    max_len=200, patience=2, seed=42, device=None, max_train_rows=None, input_mode="url",
                    log=print) -> dict:
    """Train a URL model and save the BEST epoch (by validation ROC-AUC) to out_path.

    The checkpoint is saved after every improvement, so a Colab disconnect never
    loses everything.
    """
    _set_seed(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tr = pd.read_csv(train_csv)
    if max_train_rows and len(tr) > max_train_rows:
        tr = tr.sample(n=max_train_rows, random_state=seed)
    va = pd.read_csv(val_csv)
    enc = CharEncoder(max_len, input_mode)
    Xtr, ytr = enc.encode_batch(tr["url"].tolist()), tr["label"].to_numpy(np.float32)
    Xva, yva = enc.encode_batch(va["url"].tolist()), va["label"].to_numpy(int)

    config = {"arch": arch, "max_len": max_len, "input_mode": input_mode, "vocab_size": enc.vocab_size, "emb_dim": 64,
              "conv_channels": 128, "kernel_sizes": [3, 5, 7], "lstm_hidden": 128,
              "use_lstm": arch == "cnn_bilstm", "dropout": 0.4}
    model = URLClassifier(**_model_kwargs(config)).to(device)

    # Class imbalance: give the rarer class a bigger weight in the loss.
    pos = max(ytr.sum(), 1.0)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(ytr) - pos) / pos, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)), batch_size=batch_size,
                        shuffle=True, generator=torch.Generator().manual_seed(seed))

    best_auc, best_state, bad_epochs, history = -1.0, None, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for xb, yb in loader:
            xb, yb = xb.long().to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(xb)
        val_prob = _predict_ids(model, Xva, device)
        val_auc = float(roc_auc_score(yva, val_prob)) if len(set(yva)) == 2 else float("nan")
        history.append({"epoch": epoch, "train_loss": total / len(ytr), "val_auc": val_auc,
                        "seconds": round(time.time() - t0, 1)})
        log(f"epoch {epoch}: train_loss={total / len(ytr):.4f} val_auc={val_auc:.4f} ({history[-1]['seconds']}s)")
        if val_auc > best_auc:
            best_auc, bad_epochs = val_auc, 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save({"state_dict": best_state, "config": config, "history": history}, out_path)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                log("early stopping: validation AUC stopped improving")
                break
    return {"best_val_auc": best_auc, "history": history, "path": str(out_path)}


class URLDetector:
    """Loads a trained URL model and gives phishing probabilities."""

    def __init__(self, path, device="cpu"):
        self.device = torch.device(device)
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        cfg = ckpt["config"]
        self.config = cfg
        self.encoder = CharEncoder(cfg["max_len"], cfg.get("input_mode", "url"))
        self.model = URLClassifier(**_model_kwargs(cfg))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()

    def predict_proba(self, urls) -> np.ndarray:
        urls = list(urls)
        return _predict_ids(self.model, self.encoder.encode_batch(urls), self.device)

    def predict_ids(self, ids: np.ndarray, logits: bool = False) -> np.ndarray:
        return _predict_ids(self.model, ids, self.device, logits=logits)


def main():
    ap = argparse.ArgumentParser(description="Train the URL model")
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", choices=["cnn", "cnn_bilstm"], default="cnn_bilstm")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-len", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-train-rows", type=int)
    ap.add_argument("--input-mode", choices=["url", "host"], default="url")
    a = ap.parse_args()
    r = train_url_model(a.train, a.val, a.out, a.arch, a.epochs, a.batch_size, a.lr, a.max_len,
                        seed=a.seed, max_train_rows=a.max_train_rows, input_mode=a.input_mode)
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
