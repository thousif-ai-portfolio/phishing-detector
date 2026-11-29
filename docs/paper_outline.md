# IEEE paper and report outline

Use the IEEE conference template (Overleaf: "IEEE Conference Template"). Every `[RESULT]` must be filled from `results/`. Don't round in your favour and don't drop bad numbers.

## Title
Phishing Email and Malicious URL Detection Using Character-Level CNN-BiLSTM, DistilBERT and Explainable Late Fusion

## Abstract (150–250 words)
Problem → what you built (URL CNN-BiLSTM, DistilBERT, LR fusion, LIME, web app) → datasets → main result `[RESULT: fusion F1, ROC-AUC on test]` → cross-dataset finding `[RESULT]` → one-line conclusion.

## I. Introduction
- Phishing as the most common attack vector, and why blacklists fail on new URLs.
- Contributions (bullet list):
  1. A character-level CNN-BiLSTM URL classifier compared with CNN-only and classical baselines.
  2. A fine-tuned DistilBERT email classifier.
  3. A leakage-safe late-fusion model combining email and embedded-URL evidence.
  4. Explanations (LIME, URL occlusion) in a working web application.
  5. A leakage-aware evaluation: domain-grouped splits, deduplication, cross-dataset and robustness tests.

## II. Related Work
URL detection (lexical features → URLNet, Texception); email detection (TF-IDF → BERT-based); combined and explainable approaches. Say what is missing in prior work that you address. Cite only papers you've read and verified (see `references.md`).

## III. Datasets and Preprocessing
- Table: dataset, source, rows raw, rows after cleaning, % phishing. Take these from `data/processed/*/report.json`.
- Normalization, deduplication, conflicting-label removal, domain-grouped split, near-duplicate email removal.
- `[RESULT]` % of emails containing URLs per class.

## IV. Methodology
- A. URL model: character vocabulary, embedding 64, Conv1d kernels 3/5/7 × 128, BiLSTM 128 × 2, masked max-pool, dense, sigmoid. Include a figure of the architecture.
- B. Email model: DistilBERT, max length 256, AdamW, lr 2e-5, 3 epochs, class weights.
- C. URL extraction: regex, href parsing, de-fanging, link-text mismatch.
- D. Fusion: list of the 9 features, standardization + LR, trained on the validation split with out-of-fold predictions.
- E. Explainability: LIME (200–300 samples), URL occlusion (window 3).

## V. Experimental Setup
Hardware (Colab T4, laptop CPU for timing), metrics (Acc, P, R, F1, ROC-AUC, PR-AUC, FPR, TPR at 1%/0.1% FPR, ms per item), seeds.

## VI. Results and Discussion
- Table I: URL models (`results/url_results.csv`) + ROC figure + confusion matrix.
- Table II: email models (`results/email_results.csv`).
- Table III: fusion vs email-only vs URL-only, all emails and emails with URLs (`results/fusion_results.csv`).
- Table IV: ablation (`results/fusion_ablation.csv`), CNN vs CNN+BiLSTM.
- Table V: robustness (`results/url_robustness.csv`), plus cross-dataset results.
- Seeds: mean ± std (`results/url_seeds.csv`).
- Discussion: explain *why*, especially any surprising or negative result.

## VII. Limitations
Dataset bias and age, English only, adversarial evasion, LIME instability, approximate domain extraction.

## VIII. Conclusion and Future Work

## References
IEEE style, numbered in order of first citation.

---

### Final-year report (longer version) chapters
1. Introduction · 2. Literature Review · 3. Requirements & System Design (architecture diagram, API endpoints, UI) · 4. Datasets & Preprocessing · 5. Models · 6. Implementation (folder structure, key code, screenshots) · 7. Testing (pytest list, API validation, security) · 8. Results & Evaluation · 9. Conclusion · References · Appendix (setup commands, viva Q&A not needed)

### Presentation (12–15 slides)
Title · Problem · Objectives · Architecture · Datasets & cleaning · URL model · Email model · Fusion · Explainability · Demo (live or video) · Results tables · Cross-dataset & robustness · Limitations · Future work · Thank you / Q&A
