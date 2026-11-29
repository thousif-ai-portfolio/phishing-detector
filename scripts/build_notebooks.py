"""Generates the four Colab notebooks in notebooks/.

The real logic lives in src/ (tested, reusable). Notebooks only call it, show
the results and save them. Re-run this script if you change the cells:
    python scripts\\build_notebooks.py
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "notebooks"


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}


SETUP_MD = md("""
### Setup (run every time you open this notebook)
1. Your project folder must be in Google Drive at **MyDrive/phishing-detector** (upload the whole folder once).
2. This cell connects Colab to your Drive, so every file you save lands in Drive and survives a disconnect.
""")

SETUP = code("""
from google.colab import drive
drive.mount('/content/drive')

PROJECT = '/content/drive/MyDrive/phishing-detector'
%cd {PROJECT}
import sys, os
sys.path.insert(0, PROJECT)
os.makedirs('results', exist_ok=True)
!pip install -q lime
""")

GPU = code("""
import torch
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Using:', DEVICE, torch.cuda.get_device_name(0) if DEVICE == 'cuda' else '(Runtime > Change runtime type > T4 GPU)')
""")


def nb(cells):
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


nb01 = nb([
    md("""
# 01 - Data exploration and preparation (Phases 1 and 4)
**Goal:** turn raw downloads into clean `train / val / test` CSV files, and look at the data before training anything.

Put these free files in `data/raw/` first (no login needed):
- **URLs:** UCI PhiUSIIL (`uci_phiusiil/x/PhiUSIIL_Phishing_URL_Dataset.csv`, columns `URL`, `label`; **label 0 = phishing**)
- **Emails:** Nazario phishing corpus 2022-2024 (`nazario/*.mbox`) and SpamAssassin ham (`spamassassin/x/...`)

Read each dataset page for its licence and label meaning before using it.
"""),
    SETUP_MD, SETUP,
    md("## Part A - URLs\n### A1. Look at the raw file (never trust a dataset blindly)"),
    code("""
import pandas as pd, json
URL_RAW = 'data/raw/uci_phiusiil/x/PhiUSIIL_Phishing_URL_Dataset.csv'
display(pd.read_csv(URL_RAW, nrows=5, usecols=['URL', 'label']))
print(pd.read_csv(URL_RAW, usecols=['label'])['label'].value_counts())
"""),
    md("""
### A2. Clean and split
- keeps only the host name of each URL (every legitimate PhiUSIIL URL is a bare homepage, so full URLs would let the model cheat)
- removes duplicates (after removing `http://` and `www.`)
- removes URLs that appear with **both** labels (unreliable labels)
- splits **by domain** so the same website is never in both train and test (prevents leakage)

`domain_overlap_between_splits` in the report **must be 0**.
"""),
    code("""
from src.preprocessing import prepare_url_dataset
report = prepare_url_dataset(URL_RAW, 'data/processed/urls', url_col='URL', label_col='label',
                             phishing_labels=['0'], benign_labels=['1'], host_only=True)
print(json.dumps(report, indent=2))
"""),
    md("### A3. Explore (save these plots for the report)"),
    code("""
import matplotlib.pyplot as plt
from src.preprocessing import get_host
tr = pd.read_csv('data/processed/urls/train.csv')
tr['length'] = tr['url_norm'].str.len()
tr['tld'] = tr['url'].map(lambda u: get_host(u).rsplit('.', 1)[-1])

fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
tr['label'].map({0: 'Legitimate', 1: 'Phishing'}).value_counts().plot.bar(ax=ax[0], title='Class balance (train)')
for lab, name in [(0, 'Legitimate'), (1, 'Phishing')]:
    tr[tr.label == lab]['length'].clip(upper=80).plot.hist(bins=40, alpha=0.6, ax=ax[1], label=name)
ax[1].set_title('Host name length'); ax[1].legend()
plt.tight_layout(); plt.savefig('results/eda_urls.png', dpi=200); plt.show()

print('Top TLDs among phishing:\\n', tr[tr.label == 1]['tld'].value_counts().head(10))
print('Top TLDs among legitimate:\\n', tr[tr.label == 0]['tld'].value_counts().head(10))
"""),
    md("## Part B - Emails\n### B1. Look at the raw file and find the column names"),
    code("""
!python scripts/build_email_csv.py
EMAIL_RAW = 'data/raw/emails_combined.csv'
peek = pd.read_csv(EMAIL_RAW, nrows=5)
display(peek); print(peek.columns.tolist())
"""),
    md("""
### B2. Set the column names you saw above, then clean and split
`emails_with_urls` tells us whether the **fusion model** (Phase 8) is possible:
if very few emails contain links, the URL model cannot help much - write that down as a finding.
"""),
    code("""
from src.preprocessing import prepare_email_dataset
TEXT_COL, LABEL_COL = 'text', 'label'
report = prepare_email_dataset(EMAIL_RAW, 'data/processed/emails', text_col=TEXT_COL, label_col=LABEL_COL,
                               phishing_labels=['1'], legit_labels=['0'], source_col='source')
print(json.dumps(report, indent=2))
"""),
    code("""
em = pd.read_csv('data/processed/emails/train.csv')
em['words'] = em['text'].str.split().str.len()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
em['label'].map({0: 'Legitimate', 1: 'Phishing'}).value_counts().plot.bar(ax=ax[0], title='Class balance (train)')
for lab, name in [(0, 'Legitimate'), (1, 'Phishing')]:
    em[em.label == lab]['words'].clip(upper=1000).plot.hist(bins=50, alpha=0.6, ax=ax[1], label=name)
ax[1].set_title('Email length (words)'); ax[1].legend()
plt.tight_layout(); plt.savefig('results/eda_emails.png', dpi=200); plt.show()
print(em.groupby('label')['n_urls'].describe())
"""),
    md("""
### Checklist before moving on
- [ ] URL `domain_overlap_between_splits` = 0
- [ ] Duplicates and conflicting labels removed (numbers are in the reports - quote them in your thesis)
- [ ] You know what % of emails contain URLs
- [ ] Plots saved in `results/`
"""),
])

nb02 = nb([
    md("# 02 - URL models (Phases 2 and 3)\nBaselines first, then CNN, then CNN + BiLSTM. All scored on the same **test** split."),
    SETUP_MD, SETUP, GPU,
    code("""
import pandas as pd, numpy as np, json
from src.evaluation import compute_metrics, results_table, time_inference, plot_confusion_matrix, plot_roc_curves, save_json
TRAIN, VAL, TEST = [f'data/processed/urls/{s}.csv' for s in ('train', 'val', 'test')]
test = pd.read_csv(TEST)
results, curves = {}, {}
"""),
    md("## Phase 2 - Baselines (Logistic Regression, Random Forest, TF-IDF char n-grams)\nThese run on CPU and take a few minutes."),
    code("""
from src.baselines import train_url_baselines
b = train_url_baselines(TRAIN, TEST, 'models/baselines')
results.update(b['metrics'])
for name, p in b['probs'].items():
    curves[name] = (test['label'].values, p)
results_table(results)
"""),
    md("""
## Phase 3 - Deep models
**CNN only** first, then **CNN + BiLSTM**. Comparing them is an *ablation*: it shows whether the BiLSTM actually helps.
Training saves the best epoch straight to Drive. If Colab disconnects, the saved file is safe.
"""),
    code("""
from src.url_model import train_url_model
r_cnn = train_url_model(TRAIN, VAL, 'models/url_cnn.pt', arch='cnn', epochs=5, batch_size=512, max_len=64,
                        input_mode='host', device=DEVICE)
"""),
    code("""
r_bilstm = train_url_model(TRAIN, VAL, 'models/url_cnn_bilstm.pt', arch='cnn_bilstm', epochs=5, batch_size=512,
                           max_len=64, input_mode='host', device=DEVICE)
"""),
    md("## Evaluate on the test split\nInference time is measured on **CPU, one URL at a time**, like a real web request on your laptop."),
    code("""
from src.url_model import URLDetector
for name, path in [('CNN', 'models/url_cnn.pt'), ('CNN + BiLSTM', 'models/url_cnn_bilstm.pt')]:
    det = URLDetector(path, DEVICE)
    p = det.predict_proba(test['url'].tolist())
    m = compute_metrics(test['label'], p)
    m['ms_per_item'] = time_inference(URLDetector(path, 'cpu').predict_proba, test['url'].tolist(), n_samples=300)
    results[name], curves[name] = m, (test['label'].values, p)
    plot_confusion_matrix(m['confusion_matrix'], f'URL - {name}', f'results/cm_url_{name.replace(" ", "").replace("+", "_")}.png')

table = results_table(results)
table.to_csv('results/url_results.csv'); save_json(results, 'results/url_results.json')
plot_roc_curves(curves, 'results/roc_url.png', 'URL models - ROC')
table
"""),
    md("## Stability: 3 random seeds (report mean ± std)\nOptional but examiners like it. Takes about 3x the training time."),
    code("""
scores = []
for seed in (1, 2, 3):
    train_url_model(TRAIN, VAL, f'/content/tmp_seed{seed}.pt', arch='cnn_bilstm', epochs=5, batch_size=512,
                    max_len=64, input_mode='host', seed=seed, device=DEVICE)
    p = URLDetector(f'/content/tmp_seed{seed}.pt', DEVICE).predict_proba(test['url'].tolist())
    m = compute_metrics(test['label'], p); scores.append({'seed': seed, 'f1': m['f1'], 'roc_auc': m['roc_auc']})
s = pd.DataFrame(scores); print(s); print('F1 = %.4f ± %.4f' % (s.f1.mean(), s.f1.std()))
s.to_csv('results/url_seeds.csv', index=False)
"""),
    md("## Robustness: simple attacker tricks on phishing URLs\nHow many phishing test URLs are still caught after each change?"),
    code("""
from src.evaluation import url_robustness
best = URLDetector('models/url_cnn_bilstm.pt', DEVICE)
phish = test[test.label == 1]['url'].sample(min(2000, (test.label == 1).sum()), random_state=42)
rob = url_robustness(best.predict_proba, phish)
rob.to_csv('results/url_robustness.csv', index=False); rob
"""),
    md("""
## Cross-dataset test (generalisation)
Optional (future work): download a **different** URL dataset, for example the Kaggle "Malicious URLs dataset"
(`malicious_phish.csv`, needs a free Kaggle account), into `data/raw/`.
**Check its documentation for which label value means phishing** - do not guess.
Hosts that also appear in our train/val data are removed, so the test is fair.
"""),
    code("""
from src.preprocessing import load_external_urls, get_host
EXT = 'data/raw/malicious_phish.csv'      # <- your file
ext = load_external_urls(EXT, url_col='url', label_col='type',
                         phishing_labels=['phishing'], benign_labels=['benign'])   # <- check the dataset docs
seen = set(pd.concat([pd.read_csv(TRAIN), pd.read_csv(VAL)])['url_norm'])        # our splits store host names
ext = ext[~ext['url'].map(get_host).isin(seen)]
print(len(ext), 'URLs,', ext.label.mean().round(3), 'phishing share')
m = compute_metrics(ext['label'], best.predict_proba(ext['url'].tolist()))
save_json(m, 'results/url_cross_dataset.json'); m
"""),
    md("## Explainability example (occlusion)"),
    code("""
from src.explainability import explain_url
for u in test[test.label == 1]['url'].head(5):
    ex = explain_url(u, best); print(ex['probability'], u, '->', [s['text'] for s in ex['segments']])
"""),
    md("**Next:** copy `models/url_cnn_bilstm.pt` from Drive into your laptop's `phishing-detector/models/` folder. The URL Scanner then works."),
])

nb03 = nb([
    md("# 03 - Email models (Phases 5 and 6)\nTF-IDF baseline, then fine-tuned DistilBERT. **Use a GPU runtime.**"),
    SETUP_MD, SETUP, GPU,
    code("""
import pandas as pd, numpy as np
from src.evaluation import compute_metrics, results_table, time_inference, plot_confusion_matrix, plot_roc_curves, save_json
TRAIN, VAL, TEST = [f'data/processed/emails/{s}.csv' for s in ('train', 'val', 'test')]
test = pd.read_csv(TEST)
results, curves = {}, {}
"""),
    md("## Phase 5 - Baseline: TF-IDF + Logistic Regression"),
    code("""
from src.baselines import train_email_baseline
b = train_email_baseline(TRAIN, TEST, 'models/baselines')
results.update(b['metrics'])
for name, p in b['probs'].items():
    curves[name] = (test['label'].values, p)
results_table(results)
"""),
    md("""
## Phase 6 - Fine-tune DistilBERT
Settings: learning rate 2e-5, batch 16, AdamW, class weights. On a GPU use 256 tokens and 3 epochs (below);
the laptop-CPU run reported in the documents used 128 tokens and 1 epoch.
On a T4 this takes roughly 10-40 minutes depending on dataset size. If it is too slow, set `max_train_rows=30000`.
The best epoch is saved to `models/distilbert_email` on Drive.
"""),
    code("""
from src.email_model import train_email_model
r = train_email_model(TRAIN, VAL, 'models/distilbert_email', epochs=3, batch_size=16, lr=2e-5, max_len=256,
                      device=DEVICE, max_train_rows=None)
pd.DataFrame(r['history'])
"""),
    code("""
from src.email_model import EmailDetector
det = EmailDetector('models/distilbert_email', DEVICE)
p = det.predict_proba(test['text'].fillna('').tolist(), batch_size=64)
m = compute_metrics(test['label'], p)
m['ms_per_item'] = time_inference(EmailDetector('models/distilbert_email', 'cpu').predict_proba,
                                  test['text'].fillna('').tolist(), n_samples=50)
results['DistilBERT'], curves['DistilBERT'] = m, (test['label'].values, p)
plot_confusion_matrix(m['confusion_matrix'], 'Email - DistilBERT', 'results/cm_email_distilbert.png')
table = results_table(results)
table.to_csv('results/email_results.csv'); save_json(results, 'results/email_results.json')
plot_roc_curves(curves, 'results/roc_email.png', 'Email models - ROC')
np.save('results/email_test_probs.npy', p)
table
"""),
    md("""
## Cross-dataset / cross-source test
If your CSV has a source column (Enron, Nazario ...), check performance per source.
Better: prepare a **separate** email dataset with `prepare_email_dataset` into `data/processed/emails_external`
and score its `test.csv` here. Emails that also appear in our training data are removed first.
"""),
    code("""
import os
from src.preprocessing import _near_duplicate_key
EXT = 'data/processed/emails_external/test.csv'
if os.path.exists(EXT):
    ext = pd.read_csv(EXT)
    seen = set(pd.read_csv(TRAIN)['text'].map(_near_duplicate_key))
    ext = ext[~ext['text'].map(_near_duplicate_key).isin(seen)]
    m = compute_metrics(ext['label'], det.predict_proba(ext['text'].fillna('').tolist(), batch_size=64))
    save_json(m, 'results/email_cross_dataset.json'); print(len(ext), 'emails'); display(m)
else:
    print('No external email set prepared yet.')
"""),
    md("## Explainability example (LIME)\nRemember: highlighted words show what influenced the model, not proof of phishing."),
    code("""
from src.explainability import explain_email
sample = test[test.label == 1]['text'].iloc[0]
print(sample[:500], '...')
explain_email(sample, det.predict_proba, num_samples=300)
"""),
    md("**Next:** copy the whole `models/distilbert_email/` folder from Drive to your laptop's `models/` folder."),
])

nb04 = nb([
    md("""
# 04 - Fusion model and final comparison (Phases 8, 9, 12)
**Leakage rule:** the fusion model learns from the **validation** split (the email model never trained on it),
using 5-fold out-of-fold predictions. The **test** split is used once, at the end.
"""),
    SETUP_MD, SETUP, GPU,
    code("""
import pandas as pd, numpy as np
from src.url_model import URLDetector
from src.email_model import EmailDetector
from src.fusion import FEATURE_NAMES, score_emails, feature_matrix, train_fusion, ablation, FusionModel
from src.evaluation import compute_metrics, results_table, plot_confusion_matrix, plot_roc_curves, save_json
from src.preprocessing import normalize_url

url_det = URLDetector('models/url_cnn_bilstm.pt', DEVICE)
email_det = EmailDetector('models/distilbert_email', DEVICE)
val = pd.read_csv('data/processed/emails/val.csv'); test = pd.read_csv('data/processed/emails/test.csv')

def features(df):
    raw = df['text_raw'].fillna('').astype(str).tolist()
    p, urls, probs = score_emails(raw, email_det, url_det, batch_size=64)
    return feature_matrix(p, urls, probs, raw), urls

X_val, urls_val = features(val); X_test, urls_test = features(test)
y_val, y_test = val['label'].values, test['label'].values
print('emails with URLs: val %.1f%%, test %.1f%%' % ((X_val[:, 3] > 0).mean() * 100, (X_test[:, 3] > 0).mean() * 100))
"""),
    md("### Leakage check: do email links also appear in the URL model's training data?"),
    code("""
url_train = set(pd.read_csv('data/processed/urls/train.csv')['url_norm'])
all_urls = {normalize_url(u) for us in urls_val + urls_test for u in us}
print(f'{len(all_urls & url_train)} of {len(all_urls)} email URLs were in the URL training set')
"""),
    md("## Train fusion (validation split, out-of-fold)"),
    code("""
fusion, oof = train_fusion(X_val, y_val, 'models/fusion.joblib')
print('Fusion out-of-fold on validation:'); compute_metrics(y_val, oof)
"""),
    md("## Final comparison on the TEST split"),
    code("""
fm = FusionModel('models/fusion.joblib')
idx = {n: i for i, n in enumerate(FEATURE_NAMES)}
probs = {'Email only (DistilBERT)': X_test[:, idx['p_text']],
         'URL only (max URL score)': X_test[:, idx['max_p_url']],
         'Fusion (LR)': fm.predict_proba(X_test)}
final = {k: compute_metrics(y_test, p) for k, p in probs.items()}
has_url = X_test[:, idx['log_n_urls']] > 0
final_url_subset = {k + ' [emails with URLs]': compute_metrics(y_test[has_url], p[has_url]) for k, p in probs.items()}
plot_confusion_matrix(final['Fusion (LR)']['confusion_matrix'], 'Fusion', 'results/cm_fusion.png')
plot_roc_curves({k: (y_test, p) for k, p in probs.items()}, 'results/roc_fusion.png', 'Email + URL fusion - ROC')
table = results_table({**final, **final_url_subset}); table.to_csv('results/fusion_results.csv')
save_json({**final, **final_url_subset}, 'results/fusion_results.json')
table
"""),
    md("## Ablation: which inputs matter? (out-of-fold on validation)"),
    code("""
abl = {k: compute_metrics(y_val, p) for k, p in ablation(X_val, y_val).items()}
t = results_table(abl); t.to_csv('results/fusion_ablation.csv'); t
"""),
    code("""
coef = pd.Series(fm.model[-1].coef_[0], index=FEATURE_NAMES).sort_values()
coef.plot.barh(title='Fusion weights (standardised features)', figsize=(6, 3.5))
import matplotlib.pyplot as plt; plt.tight_layout(); plt.savefig('results/fusion_weights.png', dpi=200); plt.show()
"""),
    md("## Full pipeline example (what the website shows)"),
    code("""
from src.predictor import PhishingDetector
pdet = PhishingDetector('models', DEVICE)
ex = test[(test.label == 1) & (test.n_urls > 0)]['text_raw'].iloc[0]
out = pdet.predict_email(ex)
{k: out[k] for k in ('prediction', 'confidence', 'email_risk', 'url_risk', 'suspicious_words', 'urls')}
"""),
    md("""
**Next:** copy `models/fusion.joblib` to your laptop. Copy the `results/` folder too: every number and graph in your
report and paper must come from these files.
"""),
])

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, book in [("01_data_exploration", nb01), ("02_url_model", nb02),
                       ("03_email_model", nb03), ("04_fusion_model", nb04)]:
        (OUT / f"{name}.ipynb").write_text(json.dumps(book, indent=1), encoding="utf-8")
        print("wrote", name)
