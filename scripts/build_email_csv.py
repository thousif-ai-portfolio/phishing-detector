"""Turn the raw email corpora into one labelled CSV (input for prepare_email_dataset).

Phishing:   Nazario phishing corpus (mbox files)      -> label 1
Legitimate: SpamAssassin public corpus "ham" folders  -> label 0

Bias protection:
- Email HEADERS are dropped (only Subject + body are kept). Headers differ a lot
  between a 2002 corpus and a 2024 corpus, and the model would learn the era.
- The corpus owner's name / mailbox (which appears in many Nazario bodies) is
  masked, so the model cannot learn "mentions jose = phishing".

Run from the project root:
    python scripts\\build_email_csv.py
"""
import argparse
import email
import mailbox
import re
from email import policy
from pathlib import Path

import pandas as pd

ARTIFACT_RE = re.compile(r"(?i)\bjose\b|monkey\.org|\bmonkey\b")


def _decode(part) -> str:
    payload = part.get_payload(decode=True)
    if not payload:
        return ""
    charset = part.get_content_charset() or "utf-8"
    try:
        return payload.decode(charset, errors="replace")
    except LookupError:
        return payload.decode("latin-1", errors="replace")


def body_text(msg) -> str:
    """Plain-text part if there is one, otherwise the HTML part (links stay inside)."""
    plain, html_parts = [], []
    for part in msg.walk():
        if part.is_multipart() or part.get_content_disposition() == "attachment":
            continue
        ctype = part.get_content_type()
        if ctype == "text/plain":
            plain.append(_decode(part))
        elif ctype == "text/html":
            html_parts.append(_decode(part))
    return "\n".join(plain) if any(p.strip() for p in plain) else "\n".join(html_parts)


def _subject(msg) -> str:
    try:
        return str(msg.get("subject", "") or "")
    except Exception:  # noqa: BLE001 - badly encoded headers exist in old corpora
        return ""


def to_row(msg, label: int, source: str):
    text = f"Subject: {_subject(msg)}\n\n{body_text(msg)}"
    text = ARTIFACT_RE.sub("[NAME]", text)
    return {"text": text, "label": label, "source": source}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nazario", default="data/raw/nazario")
    ap.add_argument("--spamassassin", default="data/raw/spamassassin/x")
    ap.add_argument("--out", default="data/raw/emails_combined.csv")
    a = ap.parse_args()

    rows = []
    for mbox_path in sorted(Path(a.nazario).glob("*.mbox")):
        box = mailbox.mbox(mbox_path, factory=lambda f: email.message_from_binary_file(f, policy=policy.default))
        n = 0
        for msg in box:
            if msg is not None:
                rows.append(to_row(msg, 1, f"nazario/{mbox_path.stem}"))
                n += 1
        print(f"{mbox_path.name}: {n} phishing emails")
    for folder in sorted(p for p in Path(a.spamassassin).iterdir() if p.is_dir()):
        n = 0
        for f in sorted(folder.iterdir()):
            if f.is_file() and f.name != "cmds":
                with open(f, "rb") as fh:
                    rows.append(to_row(email.message_from_binary_file(fh, policy=policy.default), 0,
                                       f"spamassassin/{folder.name}"))
                n += 1
        print(f"{folder.name}: {n} legitimate emails")

    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(f"saved {len(df)} emails -> {a.out}")
    print(df.groupby("source")["label"].agg(["count", "mean"]))


if __name__ == "__main__":
    main()
