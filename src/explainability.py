"""Explainable AI (Phase 9).

Email - LIME:
  LIME makes a few hundred copies of the email with random words removed,
  asks the model to score each copy, and sees which removed words changed the
  score the most. Those words "influenced" the prediction.

URL - occlusion:
  We hide 3 characters at a time (slide along the URL) and see how much the
  phishing probability drops. Parts whose hiding causes a big drop are the
  parts the model found suspicious.

IMPORTANT: these explanations show what influenced the MODEL. They do not
prove an email or URL is malicious.
"""
from __future__ import annotations

import numpy as np

from src.url_model import PAD

DISCLAIMER = ("Highlighted words and URL parts show what influenced the model's score. "
              "They are not proof that the email or link is malicious.")


def explain_email(text: str, predict_proba_fn, num_features: int = 10, num_samples: int = 200, seed: int = 42):
    """Return [{'word', 'weight'}]; positive weight pushes towards phishing."""
    from lime.lime_text import LimeTextExplainer

    if not text.strip():
        return []
    explainer = LimeTextExplainer(class_names=["legitimate", "phishing"], random_state=seed)

    def fn(texts):
        p = np.asarray(predict_proba_fn(list(texts)), dtype=float)
        return np.column_stack([1 - p, p])

    exp = explainer.explain_instance(text, fn, num_features=num_features, num_samples=num_samples, labels=(1,))
    return [{"word": w, "weight": round(float(wt), 4)} for w, wt in exp.as_list(label=1)]


def explain_url(url: str, url_detector, window: int = 3, top_k: int = 3) -> dict:
    """Occlusion saliency for one URL."""
    enc = url_detector.encoder
    s = enc.prepare(url)  # exactly what the model reads (full URL or host only)
    # The model reads UTF-8 BYTES; the page highlights CHARACTERS. Map each character to its bytes
    # so highlights land on the right letters even for non-English text.
    n = len(s.encode("utf-8")[: enc.max_len])
    spans, pos = [], 0
    for ch in s:
        width = len(ch.encode("utf-8"))
        if pos + width > n:
            break
        spans.append((pos, pos + width))
        pos += width
    s = s[: len(spans)]
    base_ids = enc.encode_text(s)
    if n == 0:
        return {"normalized": s, "probability": 0.0, "char_importance": [], "segments": []}
    starts = list(range(0, max(n - window + 1, 1)))
    batch = np.repeat(base_ids[None, :], len(starts) + 1, axis=0)
    for row, st in enumerate(starts, 1):
        batch[row, st:st + window] = PAD
    # Work with logits (raw scores): when the model is ~100% sure, probabilities barely move,
    # but the logit still shows how much each part of the URL contributed.
    z = url_detector.predict_ids(batch, logits=True)
    base = float(1 / (1 + np.exp(-z[0])))
    drops = z[0] - z[1:]
    imp_bytes = np.zeros(n)
    for st, d in zip(starts, drops):
        imp_bytes[st:st + window] = np.maximum(imp_bytes[st:st + window], d)
    imp = np.array([imp_bytes[a:b].max() for a, b in spans]) if spans else np.zeros(0)  # per character
    if imp.size and imp.max() > 0:
        imp = imp / imp.max()  # 0..1 relative importance

    segments = []
    if imp.size and drops.max() > 0.1:
        hot = imp >= 0.5 * imp.max()
        i = 0
        while i < len(hot):
            if hot[i]:
                j = i
                while j < len(hot) and hot[j]:
                    j += 1
                segments.append({"start": i, "end": j, "text": s[i:j], "score": round(float(imp[i:j].max()), 4)})
                i = j
            else:
                i += 1
        segments = sorted(segments, key=lambda g: -g["score"])[:top_k]
    return {"normalized": s, "probability": round(base, 4),
            "char_importance": [round(float(v), 4) for v in imp], "segments": segments}
