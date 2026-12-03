# Phishing Email and Malicious URL Detection Using Deep Learning

A web application that checks whether a **URL** or an **email** is phishing, using:

| Part | Method |
|---|---|
| URL detection | Character-level **CNN + BiLSTM** (PyTorch), with CNN-only and classical ML baselines |
| Email detection | Fine-tuned **DistilBERT** (Hugging Face), with a TF-IDF + Logistic Regression baseline |
| URL extraction | Regex + HTML link parsing, de-fanging (`hxxp`, `[.]`), link-text mismatch detection |
| Fusion | **Logistic Regression** on email score, URL scores and simple clues, trained on held-out data |
| Explainability | **LIME** for email words, **character occlusion** for URL parts |
| Web app | **Flask** API + HTML/CSS/JavaScript (one page, two tabs) |

Submitted URLs are **never opened or fetched**. They are analysed as text only.

> **Ready-to-run download:** the trained models are too large for normal GitHub files. Get **`phishing-detector-share.zip`** from this repository's **Releases** page (code + trained models + documents). Unzip it to a short path such as `D:\phishing-detector`, run `setup_once.bat` once, then `run_app.bat` (or press F5 in VS Code).

## How the parts talk to each other

```
Browser (index.html + main.js)
   │  fetch() POST JSON
   ▼
Flask app/app.py ──► src/predictor.py (PhishingDetector)
                        ├─ url_model.py      URL ──► CNN+BiLSTM ──► p_url
                        ├─ email_model.py    text ─► DistilBERT ──► p_text
                        ├─ url_extraction.py email ─► list of URLs ─► url_model
                        ├─ fusion.py         [p_text, max p_url, clues] ─► final probability
                        └─ explainability.py LIME words, URL occlusion segments
   ◄── JSON (prediction, confidence, scores, URLs, words)
```

## Folder structure

```
phishing-detector/
├── data/raw/            original downloads (not in Git)
├── data/processed/      clean train/val/test CSVs (not in Git)
├── notebooks/           01-04 Colab notebooks (training + evaluation)
├── src/                 all reusable code (tested)
│   ├── preprocessing.py   cleaning, dedupe, leakage-safe splits, URL features
│   ├── url_model.py       char encoder, CNN / CNN+BiLSTM, training, URLDetector
│   ├── email_model.py     DistilBERT fine-tuning, EmailDetector
│   ├── baselines.py       LR, RF, TF-IDF baselines
│   ├── url_extraction.py  find links inside emails
│   ├── fusion.py          fusion features, out-of-fold training, ablation
│   ├── explainability.py  LIME and URL occlusion
│   ├── evaluation.py      metrics, timing, plots, robustness tests
│   └── predictor.py       loads all models for the web app
├── models/              trained models (not in Git, share via Drive)
├── results/             metrics tables and graphs from YOUR runs
├── app/                 Flask app + templates + static (CSS, JS)
├── tests/               pytest tests
├── scripts/             build_notebooks.py
└── docs/                viva Q&A, report outline, references
```

## 1. Set up the laptop (Windows PowerShell)

Run these from inside the `phishing-detector` folder.

Create a virtual environment (a private box of packages for this project):

```powershell
py -3.13 -m venv .venv
```

Turn it on (you'll see `(.venv)` at the start of the prompt):

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell says running scripts is disabled, run this once, then activate again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Install PyTorch (CPU version, small download) and then everything else:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

```powershell
pip install -r requirements.txt
```

Check that the code works:

```powershell
python -m pytest -q
```

## 2. Get the data

These are already downloaded in `data/raw/`. All are free and need no login:

- **URLs:** UCI PhiUSIIL Phishing URL Dataset (`uci_phiusiil/`; label 0 = phishing, 1 = legitimate)
- **Phishing emails:** Nazario phishing corpus 2022–2024 (`nazario/`)
- **Legitimate emails:** SpamAssassin public corpus easy_ham, easy_ham_2 and hard_ham (`spamassassin/`)
- **Optional, for a future cross-dataset test:** the Kaggle "Malicious URLs dataset" and a recent legitimate-email corpus (these need a free Kaggle account)

## 3a. Train everything on the laptop (CPU, no Colab needed)

This is what produced the current `models/` and `results/`:

```powershell
python scripts\build_email_csv.py
```

```powershell
python -m src.preprocessing emails --input data/raw/emails_combined.csv --out data/processed/emails --text-col text --label-col label --source-col source
```

```powershell
python -m src.preprocessing urls --input data/raw/uci_phiusiil/x/PhiUSIIL_Phishing_URL_Dataset.csv --out data/processed/urls --url-col URL --label-col label --phishing-labels 0 --benign-labels 1 --host-only
```

```powershell
python scripts\run_pipeline.py url
```

```powershell
python scripts\run_pipeline.py email
```

```powershell
python scripts\run_pipeline.py fusion
```

```powershell
python scripts\build_docs.py
```

Datasets used (free, no login): UCI PhiUSIIL (URLs; label 0 = phishing), Nazario phishing corpus 2022–2024, and SpamAssassin easy_ham, easy_ham_2 and hard_ham. Because every legitimate PhiUSIIL URL is a bare homepage, the URL model is trained on **host names only** (`--host-only`), so it can't cheat by learning "has a path = phishing".

## 3b. Or train in Google Colab (free GPU)

1. Upload the whole `phishing-detector` folder (with `data/raw/` filled) to Google Drive → `MyDrive/phishing-detector`.
2. Open the notebooks from Drive in Colab, in order. Choose **Runtime → Change runtime type → T4 GPU**.
   - `01_data_exploration` cleans and splits the data
   - `02_url_model` trains the baselines, CNN and CNN+BiLSTM, then runs robustness and cross-dataset tests
   - `03_email_model` trains the TF-IDF baseline and DistilBERT
   - `04_fusion_model` trains fusion, runs the ablation and the final comparison
3. Everything is saved to Drive (`models/`, `results/`).
4. Copy back to the laptop's `models/` folder: `url_cnn_bilstm.pt`, the folder `distilbert_email/`, and `fusion.joblib`.

## Run it in VS Code

1. Install **Python** (python.org, tick "Add python.exe to PATH") and **VS Code**.
2. Unzip the project to a short path, e.g. `D:\phishing-detector`.
3. Double-click **`setup_once.bat`** once. It creates `.venv` and installs the packages.
4. In VS Code, choose **File → Open Folder…** and pick the `phishing-detector` folder. If asked, click **Yes, I trust the authors**, and install the recommended **Python** extension.
5. Press **F5**, or go to **Run and Debug** and choose **"Run Phishing Detection website"**. The terminal shows `Running on http://127.0.0.1:5000`. Open that address in a browser.
6. To run the tests, choose **"Run all tests"** in Run and Debug, or open the **Testing** panel (flask icon).

The project's `.venv` is selected automatically by `.vscode/settings.json`. If VS Code asks for an interpreter, choose `.venv\Scripts\python.exe`.

## 4. Run the website

The easiest way is to **double-click `run_app.bat`**. It starts the server with the project's own Python and opens the browser.

Or from PowerShell, with `.venv` activated:

```powershell
python app\app.py
```

Open http://127.0.0.1:5000. The URL tab works as soon as `url_cnn_bilstm.pt` is in `models/`. The email tab needs `distilbert_email/` too. Until `fusion.joblib` exists, email results use a clearly labelled fallback.

## Leakage and bias protections

- URLs are compared after removing `http(s)://` and `www.`, so the model can't learn collection artifacts.
- Duplicates and items with conflicting labels are removed **before** splitting.
- URL splits are **by domain**: no website appears in both train and test.
- Email near-duplicates (differing only by numbers, case or spacing) are removed.
- The fusion model is trained on the **validation** split with 5-fold out-of-fold predictions. The test split is used once.
- Notebook 04 counts email URLs that also appear in the URL training set.

## Security

- No URL is ever fetched (no SSRF). Input length is capped (URL 2,048, email 20,000 characters).
- Output is rendered with `textContent` only, and a strict Content-Security-Policy is set (no XSS).
- There's a simple per-IP rate limit (30 requests per minute), and the server binds to `127.0.0.1` with debug off.

## Results (laptop CPU run, held-out test splits)

Full tables and graphs are in `results/`. These were produced by `scripts/run_pipeline.py`.

| Task | Model | Accuracy | F1 | ROC-AUC | FPR |
|---|---|---|---|---|---|
| URL (30,121 hosts) | LR (lexical) | 0.7827 | 0.6092 | 0.7334 | 8.51% |
| | RF (lexical) | 0.7940 | 0.6200 | 0.7618 | 6.63% |
| | LR (TF-IDF char 3-5) | 0.8440 | 0.7304 | 0.8776 | 5.64% |
| | CNN | 0.8606 | 0.7583 | 0.8902 | 4.24% |
| | **CNN + BiLSTM** | **0.8631** | **0.7652** | **0.8936** | 4.54% |
| Email (752 emails) | LR (TF-IDF words) | 0.9907 | 0.9744 | 0.9991 | 0.33% |
| | DistilBERT | 0.9894 | 0.9712 | 0.9985 | 0.81% |
| Email + URLs | Fusion (LR) | 0.9894 | 0.9712 | 0.9963 | 0.81% |

- At a 0.1% false-positive rate, fusion detects 55.8% of phishing emails, compared with 62.3% for DistilBERT alone. On this data the URL evidence doesn't add to the email model.
- Legitimate mail is from 2002 and phishing from 2022–2024. `clean_email` hides the clearest era clues (years become `[YEAR]`; reply quoting, "X wrote:" lines and mailing-list footers are removed; HTML links count as `[URL]` like plain-text links). Scores barely changed after this, but topic differences remain (for example "linux" and "list" are top legitimate words). See `results/email_baseline_top_words.csv` and the report's Limitations section.
- Tests: 66 passed, including end-to-end edge cases with the real models.

### Extra checks on the saved models

`python scripts\run_pipeline.py extras` re-scores the saved models (no training) and writes
`url_threshold_ensemble.csv`, `url_ci.csv`, `fusion_subsets_test.csv` and `email_ci.csv` to `results/`.
Intervals are 95% bootstrap intervals on the test split (1,000 resamples). Thresholds and feature subsets are
chosen on the **validation** split only.

- **URL threshold:** the best-F1 threshold on validation is 0.43–0.48, close to 0.5. On test it changes F1 by at
  most +0.003 and raises the false-positive rate by about 1.5 points, so the app keeps 0.5.
- **URL model averaging:** averaging CNN + BiLSTM with the TF-IDF LR gives F1 0.7743 and ROC-AUC 0.8984, against
  0.7652 and 0.8936 for CNN + BiLSTM alone (F1 gain +0.009, 95% interval +0.006 to +0.012). The gain is small but
  real. The app still uses CNN + BiLSTM alone, because its URL explanations need a single character model.
- **CNN + BiLSTM vs CNN:** F1 +0.007 (interval +0.003 to +0.011): a small, real improvement.
- **Email, DistilBERT vs TF-IDF LR:** no clear difference. The accuracy gap is −0.008 to +0.011 and the F1 gap is
  −0.022 to +0.029; both intervals contain 0.
- **Fusion feature subsets:** the subset chosen on validation (`text + URL`) does not beat the email model alone on
  test. Every subset has the same test accuracy and F1. "All except URL model" looked best on validation at a
  0.1% false-positive rate (77.5%) but scores 5.8% on test. With 752 test emails, numbers at a 0.1% false-positive
  rate are not reliable: DistilBERT's 95% interval there is 55% to 97%.

## Limitations

Datasets come from different time periods and sources, which causes bias. Attackers can adapt (adversarial URLs, image-only emails). The system is English only. LIME highlights influence, not proof.
