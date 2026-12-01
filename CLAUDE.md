# Phishing Detection System: AI assistant rules

Final-year deep learning project. A Flask web app checks whether a URL or an email is phishing.
These rules are for Claude Code and Cursor (`.cursor/rules/project.mdc` points here).

## Before every task

1. Read this file, then the parts of `README.md` that relate to the task.
2. Find and **read every file you will change**, and the files that call into it, before editing.
   Don't guess at code you haven't opened.
3. If the task touches the models or the data, also read `src/predictor.py` to see how the app loads them.
4. Keep changes small and in the existing style. Don't add new dependencies without asking.

## Where things are

| Path | What it is |
|---|---|
| `app/app.py` | Flask server and API (`/`, `/api/health`, scan endpoints), rate limit, security headers |
| `app/templates/index.html` | The single page (URL Scanner and Email Scanner tabs) |
| `app/static/css/style.css` | All styling. Colors are CSS variables at the top of the file |
| `app/static/js/main.js` | Front-end logic: calls the API and renders results |
| `src/predictor.py` | `PhishingDetector`: loads every model for the app |
| `src/url_model.py` | Character-level CNN and CNN+BiLSTM for URLs |
| `src/email_model.py` | DistilBERT email classifier |
| `src/url_extraction.py` | Finds links in emails (de-fanging, link-text mismatch) |
| `src/fusion.py` | Logistic regression that combines email and URL scores |
| `src/explainability.py` | LIME (email words) and occlusion (URL parts) |
| `src/preprocessing.py`, `src/baselines.py`, `src/evaluation.py` | Data cleaning, baseline models, metrics and plots |
| `scripts/` | `run_pipeline.py` (training), `build_docs.py` (report/paper/slides), others |
| `tests/` | pytest tests |
| `models/` | Trained models (not in Git, large) |
| `results/` | Metrics, plots, screenshots used in the report |
| `docs/` | Report, IEEE paper, slides, viva questions |

## Commands (Windows, run from this folder)

- Run the app: `.\.venv\Scripts\python.exe app\app.py`, then open http://127.0.0.1:5000 (or double-click `run_app.bat`)
- Tests: `.\.venv\Scripts\python.exe -m pytest -q`
- First-time setup: `setup_once.bat`

The first scan after starting the app can take a few minutes, because the models only load on the
first request. Wait for `/api/health` to return `"ready": true` before deciding something is broken.

## Rules that must not break

- **Never fetch or open a submitted URL.** URLs are analysed as text only (no SSRF).
- **Content-Security-Policy is strict:** no inline `<script>` or `style="..."` in HTML, and no external
  CDNs. Put CSS in `style.css` and JS in `main.js`.
- Render user input with `textContent`, never `innerHTML`.
- Keep the input length caps, the rate limit, and `127.0.0.1` with debug off.
- **UI theme is black and white.** Use only the CSS variables in `style.css`. "Phishing/high risk" is solid black,
  "legitimate/low risk" is white with a black outline. Don't add colors back.
- Don't commit `models/`, `data/`, or `.venv/` (see `.gitignore`).
- Don't change reported numbers in `README.md` or `docs/` unless results were actually re-run.

## After a change

- Run the tests and report the result honestly.
- For UI changes, run the app and check both tabs in a browser.
