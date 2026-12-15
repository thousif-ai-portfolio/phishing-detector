"""Data cleaning and dataset preparation (Phases 1 and 4).

Simple idea: raw datasets are messy. The same URL appears many times, labels
are sometimes contradictory, and emails contain HTML. This file turns raw CSV
files into clean train / validation / test CSV files that the models can use.

Run from the project root, for example:
    python -m src.preprocessing urls --input data/raw/malicious_phish.csv --out data/processed/urls
    python -m src.preprocessing emails --input data/raw/phishing_email.csv --out data/processed/emails \
        --text-col text_combined --label-col label --phishing-labels 1 --legit-labels 0
"""
from __future__ import annotations

import argparse
import html
import json
import math
import re
import socket
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

SEED = 42
URL_MAX_LEN = 2048
EMAIL_MAX_CHARS = 20000

# ---------------------------------------------------------------- URL helpers
# Browsers accept any number of slashes after http(s):, and "//host" with no scheme at all.
_SCHEME_RE = re.compile(r"^(?:https?:/+|[a-z][a-z0-9+.\-]*://|//+)", re.I)
_BEFORE_QUERY_RE = re.compile(r"^[^?#]+")
_WWW_RE = re.compile(r"^www\d*\.", re.I)
IP_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")
_NUMERIC_HOST_RE = re.compile(r"^(?:0x[0-9a-f]+|[0-9]+)(?:\.(?:0x[0-9a-f]+|[0-9]+)){0,3}$")
# Used to find URLs inside email text (also used by url_extraction.py).
URL_RE = re.compile(r"""(?i)\b(?:(?:https?|ftp)://|www\.)[^\s<>"'(){}\[\]]+""")
EMAIL_ADDR_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")

SUSPICIOUS_WORDS = (
    "login", "signin", "sign-in", "verify", "account", "update", "secure", "bank",
    "confirm", "password", "webscr", "ebayisapi", "paypal", "free", "bonus", "wallet",
)
SHORTENERS = {
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly",
    "rebrand.ly", "cutt.ly", "shorturl.at", "tiny.cc", "rb.gy", "t.ly",
}
_SECOND_LEVEL = {"co", "com", "ac", "gov", "org", "net", "edu", "gob", "nic"}


def normalize_url(url: str) -> str:
    """Make URLs comparable: remove scheme (http://) and leading www., lowercase host.

    Why: in many datasets benign URLs have no "http://" while phishing URLs do.
    A model could "cheat" by learning that difference, so we remove it.

    Browsers read "\\" as "/" (before any ? or #), so we do too. Otherwise
    'http://evil.xyz\\@paypal.com' looks like paypal.com but opens evil.xyz.
    """
    url = str(url).strip().strip("\"'<>")
    url = _BEFORE_QUERY_RE.sub(lambda m: m.group(0).replace("\\", "/"), url)
    url = _SCHEME_RE.sub("", url)
    url = _WWW_RE.sub("", url)
    url = url.rstrip("/")
    host, sep, rest = url.partition("/")
    return host.lower() + sep + rest


def get_host(url: str) -> str:
    """Return just the host name, e.g. 'login.paypal.com'.

    - IPv6 hosts keep their brackets: 'http://[::1]:8080/x' -> '[::1]'
    - Non-English (Unicode) host names are converted to their ASCII 'punycode' form
      ('pаypal.com' with a Cyrillic 'а' -> 'xn--pypal-4ve.com'). This is how browsers
      really see them, and it exposes look-alike tricks.
    - Disguised IP addresses are written normally: 'http://3232235777/' -> '192.168.1.1'
    """
    norm = normalize_url(url)
    host = re.split(r"[/?#]", norm, maxsplit=1)[0]
    host = host.rsplit("@", 1)[-1]  # drop "user@" part
    if host.startswith("["):  # IPv6 literal
        end = host.find("]")
        return host[: end + 1] if end != -1 else host
    host = host.split(":")[0]  # drop port
    if not host.isascii():
        try:
            host = host.encode("idna").decode("ascii")
        except UnicodeError:
            pass  # invalid international name: keep as typed
    host = host.rstrip(".")  # "paypal.com." is the same website as "paypal.com"
    if _NUMERIC_HOST_RE.match(host):
        try:
            host = socket.inet_ntoa(socket.inet_aton(host))  # only converts text, no network access
        except OSError:
            pass  # not a valid IP: keep as typed
    return host


def get_domain(url: str) -> str:
    """Approximate registered domain, e.g. 'login.paypal.com' -> 'paypal.com'.

    Used to split data so the same website never appears in both train and test.
    (Approximation without downloading the public suffix list.)
    """
    host = get_host(url)
    if IP_RE.match(host):
        return host
    parts = [p for p in host.split(".") if p]
    if len(parts) >= 3 and len(parts[-1]) == 2 and parts[-2] in _SECOND_LEVEL:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in counts.values())


LEXICAL_FEATURES = [
    "url_length", "host_length", "path_length", "num_dots", "num_hyphens",
    "num_digits", "digit_ratio", "num_special", "has_at", "has_ip_host",
    "num_subdomains", "suspicious_word_count", "is_shortener", "entropy",
    "has_double_slash_in_path", "tld_length", "has_punycode",
]


def url_lexical_features(url: str) -> dict:
    """Hand-made numbers that describe a URL (used by the ML baselines and fusion).

    Note: we deliberately do NOT use "starts with https" because that mostly
    reflects how the dataset was collected, not whether the URL is phishing.
    """
    norm = normalize_url(url)
    low = norm.lower()
    host = get_host(url)
    path = norm.split("/", 1)[1] if "/" in norm else ""
    digits = sum(c.isdigit() for c in norm)
    return {
        "url_length": len(norm),
        "host_length": len(host),
        "path_length": len(path),
        "num_dots": norm.count("."),
        "num_hyphens": norm.count("-"),
        "num_digits": digits,
        "digit_ratio": digits / max(len(norm), 1),
        "num_special": sum(norm.count(c) for c in "@?=&%_~+"),
        "has_at": int("@" in norm),
        "has_ip_host": int(bool(IP_RE.match(host)) or host.startswith("[")),
        "num_subdomains": max(host.count(".") - 1, 0),
        "suspicious_word_count": sum(w in low for w in SUSPICIOUS_WORDS),
        "is_shortener": int(get_domain(url) in SHORTENERS),
        "entropy": _entropy(norm),
        "has_double_slash_in_path": int("//" in path),
        "tld_length": len(host.rsplit(".", 1)[-1]) if "." in host else 0,
        "has_punycode": int("xn--" in host),
    }


def lexical_matrix(urls) -> np.ndarray:
    return np.array([[f[k] for k in LEXICAL_FEATURES] for f in map(url_lexical_features, urls)], dtype=np.float32)


# -------------------------------------------------------------- email helpers
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_QUOTE_RE = re.compile(r"(?m)^[ \t]*(?:>[ \t]?)+")                 # "> > quoted reply" markers
_WROTE_RE = re.compile(r"(?im)^[^\n]{0,200}\bwrote:[ \t]*$")      # "On Mon, Bob wrote:"
_LIST_FOOTER_RE = re.compile(r"(?is)\n[ \t]*[_=-]{20,}[ \t]*\n[^\n]*mailing list.*$")
_RULE_RE = re.compile(r"[_=*~-]{5,}")                              # "______" separator lines
def clean_email(text: str, max_chars: int = EMAIL_MAX_CHARS) -> str:
    """Turn raw email text (maybe HTML) into plain readable text.

    - removes <script>/<style> blocks and HTML tags
    - replaces links with the word [URL] (the URL model handles links separately)
    - replaces email addresses with [EMAIL]
    - collapses extra spaces

    It also hides "era" clues. Our legitimate mail is from 2002 mailing lists and our
    phishing from 2022-2024, so years, "> " reply quoting, "X wrote:" lines and list
    footers almost perfectly separate the classes without saying anything about phishing.
    """
    t = html.unescape(str(text))
    t = re.sub(r"(?is)<(script|style)\b.*?</\1\s*>", " ", t)
    t = _LIST_FOOTER_RE.sub("\n", t)
    # An HTML link counts as [URL] too, like a plain-text one (before, HTML links simply vanished).
    t = re.sub(r"(?is)<a\b[^>]*>", " [URL] ", t)
    t = re.sub(r"(?s)<[^>]+>", " ", t)
    t = _WROTE_RE.sub(" ", t)  # after tag removal, so a ">" that closes a tag is never touched
    t = _QUOTE_RE.sub("", t)
    t = URL_RE.sub(" [URL] ", t)
    t = EMAIL_ADDR_RE.sub(" [EMAIL] ", t)
    t = _YEAR_RE.sub(" [YEAR] ", t)
    t = _RULE_RE.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t[:max_chars]


def _near_duplicate_key(text: str) -> str:
    """Emails that differ only by numbers/spacing/case count as duplicates."""
    t = re.sub(r"\d+", "0", text.lower())
    return re.sub(r"\s+", " ", t).strip()


# --------------------------------------------------------------- splitting
def _group_split(df: pd.DataFrame, group_col: str, val_size: float, test_size: float, seed: int):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trval_idx, test_idx = next(gss.split(df, groups=df[group_col]))
    trval, test = df.iloc[trval_idx], df.iloc[test_idx]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=val_size / (1 - test_size), random_state=seed)
    tr_idx, val_idx = next(gss2.split(trval, groups=trval[group_col]))
    return trval.iloc[tr_idx], trval.iloc[val_idx], test


def _stratified_split(df: pd.DataFrame, val_size: float, test_size: float, seed: int):
    trval, test = train_test_split(df, test_size=test_size, stratify=df["label"], random_state=seed)
    train, val = train_test_split(trval, test_size=val_size / (1 - test_size), stratify=trval["label"], random_state=seed)
    return train, val, test


def _balance(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    n = df["label"].value_counts().min()
    return df.groupby("label", group_keys=False).sample(n=n, random_state=seed)


def _norm_labels(values) -> set[str]:
    return {str(v).strip().lower() for v in values}


def _split_summary(splits: dict) -> dict:
    return {
        name: {"rows": int(len(d)), "phishing": int(d["label"].sum()), "legitimate": int((d["label"] == 0).sum())}
        for name, d in splits.items()
    }


# ------------------------------------------------------------ URL dataset
def prepare_url_dataset(
    input_csv: str,
    out_dir: str,
    url_col: str = "url",
    label_col: str = "type",
    phishing_labels=("phishing",),
    benign_labels=("benign",),
    max_rows: int | None = None,
    balance: bool = False,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = SEED,
    host_only: bool = False,
) -> dict:
    """Clean a labelled URL CSV and save train/val/test CSVs.

    Leakage protection: split by DOMAIN, so pages from the same website never
    appear in both training and testing.

    host_only=True keeps only the host name of every URL (both classes). Use it
    when one class has no paths at all, otherwise the model learns that shortcut.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(input_csv, usecols=[url_col, label_col], dtype=str, on_bad_lines="skip")
    report = {"raw_rows": int(len(df))}
    df = df.rename(columns={url_col: "url", label_col: "raw_label"}).dropna()
    df["raw_label"] = df["raw_label"].str.strip().str.lower()
    phish, benign = _norm_labels(phishing_labels), _norm_labels(benign_labels)
    report["raw_label_counts"] = {k: int(v) for k, v in df["raw_label"].value_counts().items()}
    df = df[df["raw_label"].isin(phish | benign)].copy()
    df["label"] = df["raw_label"].isin(phish).astype(int)
    df["url"] = df["url"].str.strip()
    df = df[(df["url"].str.len() > 3) & (df["url"].str.len() <= URL_MAX_LEN)]
    if host_only:
        df["url"] = df["url"].map(get_host)
        df = df[df["url"].str.contains(".", regex=False)]
    df["url_norm"] = df["url"].map(normalize_url)
    report["host_only"] = host_only
    report["rows_after_label_filter"] = int(len(df))

    # Same URL with BOTH labels = unreliable label -> drop all copies.
    n_labels = df.groupby("url_norm")["label"].nunique()
    conflicting = n_labels[n_labels > 1].index
    report["conflicting_label_urls_removed"] = int(len(conflicting))
    df = df[~df["url_norm"].isin(conflicting)]
    before = len(df)
    df = df.drop_duplicates("url_norm")
    report["duplicates_removed"] = int(before - len(df))

    if balance:
        df = _balance(df, seed)
    if max_rows and len(df) > max_rows:
        df, _ = train_test_split(df, train_size=max_rows, stratify=df["label"], random_state=seed)
    df["domain"] = df["url"].map(get_domain)

    train, val, test = _group_split(df, "domain", val_size, test_size, seed)
    splits = {"train": train, "val": val, "test": test}
    cols = ["url", "url_norm", "label", "domain"]
    for name, d in splits.items():
        d[cols].to_csv(out / f"{name}.csv", index=False)

    overlap = (set(train["domain"]) & set(test["domain"])) | (set(train["domain"]) & set(val["domain"]))
    report["domain_overlap_between_splits"] = int(len(overlap))  # must be 0
    report["splits"] = _split_summary(splits)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report


def load_external_urls(input_csv, url_col, label_col, phishing_labels, benign_labels, exclude_csvs=()) -> pd.DataFrame:
    """Load a second URL dataset for CROSS-DATASET testing.

    Removes any URL that also appears in our own train/val data (exclude_csvs),
    so the test is fair.
    """
    df = pd.read_csv(input_csv, usecols=[url_col, label_col], dtype=str, on_bad_lines="skip").dropna()
    df = df.rename(columns={url_col: "url", label_col: "raw_label"})
    df["raw_label"] = df["raw_label"].str.strip().str.lower()
    phish, benign = _norm_labels(phishing_labels), _norm_labels(benign_labels)
    df = df[df["raw_label"].isin(phish | benign)].copy()
    df["label"] = df["raw_label"].isin(phish).astype(int)
    df["url_norm"] = df["url"].map(normalize_url)
    df = df.drop_duplicates("url_norm")
    seen = set()
    for p in exclude_csvs:
        seen |= set(pd.read_csv(p, usecols=["url_norm"])["url_norm"])
    return df[~df["url_norm"].isin(seen)][["url", "url_norm", "label"]].reset_index(drop=True)


# ---------------------------------------------------------- email dataset
def prepare_email_dataset(
    input_csv: str,
    out_dir: str,
    text_col: str = "text",
    label_col: str = "label",
    phishing_labels=("1",),
    legit_labels=("0",),
    subject_col: str | None = None,
    source_col: str | None = None,
    max_rows: int | None = None,
    balance: bool = False,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = SEED,
) -> dict:
    """Clean a labelled email CSV and save train/val/test CSVs.

    Keeps the raw text too (text_raw), because URL extraction and fusion need
    the original links.
    """
    from src.url_extraction import extract_urls

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    usecols = [c for c in (text_col, label_col, subject_col, source_col) if c]
    df = pd.read_csv(input_csv, usecols=usecols, dtype=str, on_bad_lines="skip")
    report = {"raw_rows": int(len(df))}
    df = df.dropna(subset=[text_col, label_col])
    df["raw_label"] = df[label_col].str.strip().str.lower()
    report["raw_label_counts"] = {k: int(v) for k, v in df["raw_label"].value_counts().items()}
    phish, legit = _norm_labels(phishing_labels), _norm_labels(legit_labels)
    df = df[df["raw_label"].isin(phish | legit)].copy()
    df["label"] = df["raw_label"].isin(phish).astype(int)
    raw = df[text_col].astype(str)
    if subject_col:
        raw = df[subject_col].fillna("").astype(str) + "\n" + raw
    df["text_raw"] = raw.str.slice(0, EMAIL_MAX_CHARS * 2)
    df["text"] = df["text_raw"].map(clean_email)
    df["source"] = df[source_col].fillna("unknown") if source_col else "unknown"
    df = df[df["text"].str.len() >= 20]

    df["dup_key"] = df["text"].map(_near_duplicate_key)
    n_labels = df.groupby("dup_key")["label"].nunique()
    conflicting = n_labels[n_labels > 1].index
    report["conflicting_label_emails_removed"] = int(len(conflicting))
    df = df[~df["dup_key"].isin(conflicting)]
    before = len(df)
    df = df.drop_duplicates("dup_key")
    report["duplicates_removed"] = int(before - len(df))

    if balance:
        df = _balance(df, seed)
    if max_rows and len(df) > max_rows:
        df, _ = train_test_split(df, train_size=max_rows, stratify=df["label"], random_state=seed)

    df["n_urls"] = df["text_raw"].map(lambda t: len(extract_urls(t)))
    # Fusion check: the fusion model needs emails that actually contain links.
    report["emails_with_urls"] = {
        "phishing": f"{(df[df.label == 1].n_urls > 0).mean():.1%}",
        "legitimate": f"{(df[df.label == 0].n_urls > 0).mean():.1%}",
        "total_count": int((df.n_urls > 0).sum()),
    }

    train, val, test = _stratified_split(df, val_size, test_size, seed)
    splits = {"train": train, "val": val, "test": test}
    cols = ["text_raw", "text", "label", "source", "n_urls"]
    for name, d in splits.items():
        d[cols].to_csv(out / f"{name}.csv", index=False)
    report["splits"] = _split_summary(splits)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report


# --------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description="Prepare datasets")
    sub = ap.add_subparsers(dest="kind", required=True)
    u = sub.add_parser("urls")
    u.add_argument("--input", required=True)
    u.add_argument("--out", default="data/processed/urls")
    u.add_argument("--url-col", default="url")
    u.add_argument("--label-col", default="type")
    u.add_argument("--phishing-labels", nargs="+", default=["phishing"])
    u.add_argument("--benign-labels", nargs="+", default=["benign"])
    u.add_argument("--max-rows", type=int)
    u.add_argument("--balance", action="store_true")
    u.add_argument("--host-only", action="store_true")
    e = sub.add_parser("emails")
    e.add_argument("--input", required=True)
    e.add_argument("--out", default="data/processed/emails")
    e.add_argument("--text-col", default="text")
    e.add_argument("--label-col", default="label")
    e.add_argument("--subject-col")
    e.add_argument("--source-col")
    e.add_argument("--phishing-labels", nargs="+", default=["1"])
    e.add_argument("--legit-labels", nargs="+", default=["0"])
    e.add_argument("--max-rows", type=int)
    e.add_argument("--balance", action="store_true")
    a = ap.parse_args()
    if a.kind == "urls":
        r = prepare_url_dataset(a.input, a.out, a.url_col, a.label_col, a.phishing_labels, a.benign_labels, a.max_rows,
                                a.balance, host_only=a.host_only)
    else:
        r = prepare_email_dataset(a.input, a.out, a.text_col, a.label_col, a.phishing_labels, a.legit_labels,
                                  a.subject_col, a.source_col, a.max_rows, a.balance)
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
