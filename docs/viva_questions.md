# Viva preparation: questions and answers

Answers are short and simple. All numbers come from `results/` (held-out test splits).

## Problem and motivation

**1. Why not just use a blacklist?**
A blacklist only knows URLs that someone has already reported. New phishing sites appear every day and live for hours, so a learned model can flag a URL it has never seen.

**2. Why detect both emails and URLs?**
Some phishing emails have convincing text but a bad link. Others have no link and just ask for a reply or money. Looking at both covers more attacks, and the fusion results show whether combining them helps (`results/fusion_results.csv`).

## URL model

**3. Why character-level instead of word-level for URLs?**
URLs aren't sentences. Tricks like `paypa1.com`, random strings and extra hyphens live at the character level, and characters also avoid an "unknown word" problem.

**4. What does the CNN do and what does the BiLSTM add?**
The CNN slides windows of 3, 5 and 7 characters and detects local patterns such as `-login`, `@` or `.xyz`. The BiLSTM reads the sequence of those patterns in both directions, so it captures order and context, like a brand name in the subdomain vs in the path. The CNN-only vs CNN+BiLSTM ablation measures whether this helps. It does, a little: F1 went from 0.7583 to 0.7652 and ROC-AUC from 0.8902 to 0.8936, at the cost of a slower model: the BiLSTM reads the sequence step by step, but it still takes only a few milliseconds per URL on a laptop CPU (about 1 ms for the CNN vs 3-4 ms for the CNN + BiLSTM in our measurements).

**5. What is an embedding?**
A learned list of numbers for each character. Characters that behave similarly end up with similar lists.

**6. Why max length 64?**
The model reads only the host name (e.g. `login.paypal.com`), and almost all host names are shorter than 64 characters. A fixed length keeps training fast and memory predictable on a laptop CPU. The code also supports full URLs with length 200 (`input_mode="url"`).

**7. Why remove `http://` and `www.`?**
In the dataset, legitimate URLs often lack a scheme while phishing URLs have one. Without normalization the model could learn "has http = phishing", a dataset artifact rather than a real signal.

**8. Why masked max-pooling?**
URLs are padded with zeros to length 200. The mask makes sure padding never wins the max, so only real characters count.

## Email model

**9. Why DistilBERT and not BERT?**
DistilBERT is about 40% smaller and 60% faster, keeps most of BERT's accuracy, and trains on a free Colab T4. Its CPU inference is fast enough for a laptop demo.

**10. What does fine-tuning mean?**
Starting from a model pre-trained on general English, we train it a little more on labelled emails with a small learning rate (2e-5), so it learns the new task without forgetting language.

**11. Why replace links with `[URL]` in the email text?**
Links are handled by the URL model. Replacing them stops DistilBERT from memorising specific domains and keeps the two models' jobs separate.

**12. How did you handle class imbalance?**
With class-weighted loss: mistakes on the rarer class cost more. We also report precision, recall, F1 and PR-AUC, not just accuracy.

## Fusion

**13. Why Logistic Regression for fusion?**
It has few inputs and little data, so a simple, interpretable model is enough. Its weights show how much each input matters (`results/fusion_weights.png`).

**14. How did you avoid leakage in fusion?**
The email model's predictions on its own training data are over-confident. Fusion is trained only on the validation split, which neither base model trained on, and its score is measured with 5-fold out-of-fold predictions. The test split is used once.

**15. What happens when an email has no links?**
The URL features are zero, so fusion relies on the text score and the other clues. We report results separately for emails with URLs.

## Data and evaluation

**16. What leakage did you check for?**
Duplicates (after normalization), near-duplicate emails, conflicting labels, the same domain in train and test (we split by domain), and email URLs that also appear in the URL training set.

**17. Why report FPR and TPR at low FPR?**
False alarms on real business mail are costly, so users stop trusting the tool. TPR at 1% / 0.1% FPR shows how much phishing we catch when false alarms are kept very low.

**18. Accuracy is high. Is the model really that good?**
Not necessarily. The legitimate emails (SpamAssassin) are from 2002 and the phishing emails (Nazario) are from 2022–2024. In the first run, the TF-IDF baseline's most important words included "2024", "2023" and "2022" for phishing and "2002" and "mailing list" for legitimate mail. I measured these clues: years, "> " reply quoting, "X wrote:" lines and mailing-list footers each appeared in 25–55% of one class and almost 0% of the other, and HTML links were being deleted so phishing emails lost their [URL] marker. The cleaning step now hides all of these, and I retrained. The scores barely changed (DistilBERT F1 0.964 → 0.971), so the models weren't mainly relying on them. Topic differences remain (tech mailing-list words such as "linux"), so a time-matched corpus is still future work.

**18b. Why are your URL scores lower than in many papers (ROC-AUC 0.894, not 0.99)?**
In PhiUSIIL, every legitimate URL is a bare homepage, while many phishing URLs have long paths. A model trained on full URLs could get a near-perfect score just by checking "has a path". I removed that shortcut by training on host names only, for both classes, and by splitting by domain so no website appears in both train and test. The lower score is the honest one.

**18c. Why did the simple TF-IDF model beat DistilBERT on emails?**
Because the dataset makes the task too easy, as explained in Q18: single topic words (such as "linux" or "password") separate the classes well, and a linear model captures that directly. The gap is now small (F1 0.974 vs 0.971), and DistilBERT has the better ROC-AUC on the same test split. DistilBERT was also trained on a small CPU budget (1 epoch, 128 tokens). On harder, time-matched data, the transformer's understanding of sentences should matter more.

**18d. What did fusion add?**
On this data, nothing measurable. F1 is the same as DistilBERT alone (0.971), and at a very strict 0.1% false-positive rate, fusion caught 55.8% of phishing emails compared with 62.3% for DistilBERT alone. The URL model was trained on PhiUSIIL host names, and the links inside 2002 SpamAssassin emails look very different (domain shift), so URL-only scoring on emails is weak (ROC-AUC 0.66). In the first run, before the era clues were removed, fusion did help at 0.1% FPR (58.7% vs 36.2%). That gain disappeared once the email model got stronger. Fusion is still useful in the app, because it shows which links are risky and why.

**19. What is PR-AUC and why use it?**
The area under the precision-recall curve. It's more informative than ROC-AUC when classes are imbalanced.

**20. What robustness tests did you do?**
We changed phishing URLs (added https or www, homoglyphs like `o→0`, a benign-looking path, extra hyphens) and measured how many are still detected (`results/url_robustness.csv`).

## Explainability

**21. How does LIME work?**
It creates many copies of the email with random words removed, scores each with the model, and fits a simple linear model to see which words changed the score most.

**22. Do highlighted words prove the email is phishing?**
No. They show what influenced the model's score. A word like "account" can appear in legitimate emails too.

**23. How do you explain URL predictions?**
With occlusion: we hide 3 characters at a time and measure the drop in phishing probability. Parts with large drops are highlighted.

## System and security

**24. Does your system visit the URL?**
Never. Visiting attacker URLs is dangerous and could be abused to make the server request internal addresses (SSRF). Everything is text analysis.

**25. How did you secure the web app?**
Input length limits, JSON validation, rendering with `textContent` only (no XSS), a strict Content-Security-Policy, rate limiting, binding to localhost and debug mode off.

**26. Why no database?**
The task is stateless: input in, prediction out. A database adds complexity without improving detection.

## Limitations and future work

**27. Main limitations?**
Dataset age and source bias, English only, no image or attachment analysis, adversarial adaptation, and LIME can be unstable between runs.

**28. Future work?**
Multilingual models, HTML/visual page analysis, a browser extension, continuous retraining on fresh PhishTank/OpenPhish data, and adversarial training.
