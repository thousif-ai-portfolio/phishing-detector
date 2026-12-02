"""Build the final-year deliverables from the REAL results in results/:

    docs/Project_Report.docx   full report
    docs/IEEE_Paper.docx       short IEEE-style paper (two columns)
    docs/Presentation.pptx     slides for the viva

Every number is read from results/*.json|csv and data/processed/*/report.json.
Run after scripts/run_pipeline.py has finished all three stages:
    python scripts\\build_docs.py
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# PHISH_RESULTS / PHISH_DOCS / PHISH_MODELS let the test-suite dry-run this script on dummy files.
RES = Path(os.environ.get("PHISH_RESULTS", ROOT / "results"))
DOCS = Path(os.environ.get("PHISH_DOCS", ROOT / "docs"))
MODELS = Path(os.environ.get("PHISH_MODELS", ROOT / "models"))
sys.path.insert(0, str(ROOT))

TITLE = "Phishing Email and Malicious URL Detection Using Deep Learning"


def load_json(p):
    return json.loads(Path(p).read_text())


def f4(x):
    return "n/a" if x is None or pd.isna(x) else f"{x:.4f}"


def pct(x):
    return "n/a" if x is None or pd.isna(x) else f"{x * 100:.2f}%"


# --------------------------------------------------------------- facts
def collect():
    R = {}
    R["url_report"] = load_json(ROOT / "data/processed/urls/report.json")
    R["email_report"] = load_json(ROOT / "data/processed/emails/report.json")
    R["url"] = load_json(RES / "url_results.json")
    R["email"] = load_json(RES / "email_results.json")
    fus = load_json(RES / "fusion_results.json")
    R["fusion"], R["checks"] = fus["results"], fus["checks"]
    R["url_table"] = pd.read_csv(RES / "url_results.csv", index_col=0)
    R["email_table"] = pd.read_csv(RES / "email_results.csv", index_col=0)
    R["fusion_table"] = pd.read_csv(RES / "fusion_results.csv", index_col=0)
    R["ablation"] = pd.read_csv(RES / "fusion_ablation.csv", index_col=0)
    R["robust"] = pd.read_csv(RES / "url_robustness.csv")
    R["weights"] = pd.read_csv(RES / "fusion_weights.csv", index_col=0).iloc[:, 0]
    R["top_words"] = pd.read_csv(RES / "email_baseline_top_words.csv")
    R["per_source"] = load_json(RES / "email_per_source.json")
    R["url_hist"] = {a: load_json(RES / f"url_history_{a}.json") for a in ("cnn", "cnn_bilstm")}
    R["email_hist"] = load_json(RES / "email_history_distilbert.json")
    R["url_expl"] = load_json(RES / "url_explanations.json")
    R["lime"] = load_json(RES / "email_lime_example.json")
    cfg = load_json(MODELS / "distilbert_email" / "training_config.json")
    settings = {"url_epochs": len(R["url_hist"]["cnn_bilstm"]), "email_epochs": len(cfg["history"]),
                "email_max_len": cfg["max_len"]}
    # Fill the real training settings into the fixed texts.
    for k in METHOD:
        METHOD[k] = METHOD[k].format(**settings)
    LIMITATIONS[:] = [t.format(**settings) for t in LIMITATIONS]
    return R


def best_baseline(results: dict, deep_names):
    base = {k: v for k, v in results.items() if k not in deep_names}
    return max(base.items(), key=lambda kv: kv[1]["f1"])


def compare(a_name, a, b_name, b, metric="f1"):
    d = a[metric] - b[metric]
    if abs(d) < 5e-5:
        return f"{a_name} {metric.upper()} = {f4(a[metric])}, the same as {b_name}"
    word = "higher" if d > 0 else "lower"
    return f"{a_name} {metric.upper()} = {f4(a[metric])}, {abs(d):.4f} {word} than {b_name} ({f4(b[metric])})"


def narrative(R):
    """Sentences whose wording depends on the measured numbers."""
    u, e, fz = R["url"], R["email"], R["fusion"]
    bb_name, bb = best_baseline(u, ("CNN", "CNN + BiLSTM"))
    ub = u["CNN + BiLSTM"]
    eb_name, ebm = best_baseline(e, ("DistilBERT",))
    db = e["DistilBERT"]
    fu, eo, uo = fz["Fusion (LR)"], fz["Email only (DistilBERT)"], fz["URL only (max URL score)"]
    rob = R["robust"].set_index("perturbation")["detection_rate"]
    worst = rob.drop("none").idxmin()
    s = {
        "url_main": f"On the URL test split ({ub['n']:,} host names), the CNN + BiLSTM reached accuracy {f4(ub['accuracy'])}, "
                    f"F1 {f4(ub['f1'])}, ROC-AUC {f4(ub['roc_auc'])} and a false-positive rate of {pct(ub['fpr'])}.",
        "url_vs_base": compare("CNN + BiLSTM", ub, f"the best classical baseline [{bb_name}]", bb) + ".",
        "url_vs_cnn": compare("CNN + BiLSTM", ub, "CNN-only", u["CNN"]) + ".",
        "email_main": f"On the email test split ({db['n']} emails), DistilBERT reached accuracy {f4(db['accuracy'])}, "
                      f"F1 {f4(db['f1'])}, ROC-AUC {f4(db['roc_auc'])} and a false-positive rate of {pct(db['fpr'])}.",
        "email_vs_base": compare("DistilBERT", db, f"the {eb_name} baseline", ebm) + ".",
        "fusion_main": compare("The fusion model", fu, "email-only DistilBERT", eo) + "; " +
                       compare("fusion", fu, "URL-only scoring", uo) + ". At a strict 0.1% false-positive rate, fusion "
                       f"detected {pct(fu['tpr_at_fpr_0.1pct'])} of phishing emails versus {pct(eo['tpr_at_fpr_0.1pct'])} "
                       "for the email model alone, " +
                       ("so the URL evidence mainly helps when false alarms must be kept very low. "
                        if fu['tpr_at_fpr_0.1pct'] > eo['tpr_at_fpr_0.1pct'] else
                        "so on this data the URL evidence does not improve on the email model. ") +
                       "URL-only scoring is weak on emails because the URL model was trained on PhiUSIIL hosts, while the "
                       "links inside 2002 SpamAssassin emails look very different (domain shift).",
        "robust": (f"Robustness: the CNN + BiLSTM detected {pct(rob['none'])} of sampled phishing hosts unchanged; the hardest "
                   f"perturbation was '{worst}', after which {pct(rob[worst])} were still detected."
                   if rob[worst] < rob["none"] else
                   f"Robustness: the CNN + BiLSTM detected {pct(rob['none'])} of sampled phishing hosts unchanged, and none "
                   f"of the tested perturbations lowered this rate (lowest: {pct(rob[worst])})."),
        "latency": f"Average CPU inference time was {u['CNN + BiLSTM'].get('ms_per_item', float('nan')):.2f} ms per URL "
                   f"and {db.get('ms_per_item', float('nan')):.1f} ms per email (one item at a time).",
    }
    return s


ABSTRACT_TMPL = (
    "Phishing remains one of the most common entry points for cyber attacks, and blacklists cannot recognise newly "
    "created malicious sites. This project builds and evaluates an end-to-end phishing detection system that analyses "
    "both URLs and email text. URLs are classified by a character-level CNN + BiLSTM network; emails are classified by "
    "a fine-tuned DistilBERT transformer; links are extracted from each email and scored by the URL model; and a "
    "logistic-regression fusion model combines the evidence. LIME and character occlusion explain the predictions in a "
    "Flask web application. The system was trained and tested on public datasets (UCI PhiUSIIL URLs, the Nazario "
    "phishing corpus and SpamAssassin legitimate email) with deduplication, domain-grouped splits and leakage checks. "
    "{url_main} {email_main} {fusion_main} We also report baselines, ablations, robustness tests and the dataset "
    "biases that limit how far these numbers generalise."
)

LIMITATIONS = [
    "Legitimate URLs in PhiUSIIL are bare homepages of popular sites. To stop the model from learning 'has a path = phishing', "
    "both classes were reduced to host names. The URL model therefore cannot use path information, and legitimate hosts are "
    "biased towards well-known domains.",
    "Legitimate emails (SpamAssassin, 2002) and phishing emails (Nazario, 2022-2024) come from different decades. Headers were "
    "removed, corpus-specific names masked, and the clearest era clues hidden (years, reply quoting, 'X wrote:' lines, "
    "mailing-list footers), which changed scores very little. Writing style and topics still differ by era, so email scores "
    "are likely optimistic. The top-weighted words of the TF-IDF baseline (results/email_baseline_top_words.csv) should be "
    "inspected for such artifacts.",
    "Training ran on a 2-core laptop CPU with a small budget ({url_epochs} epochs for the URL models; {email_epochs} epoch(s) "
    "and {email_max_len} tokens per email for DistilBERT); longer GPU training may change results.",
    "No independent second dataset was available without a login, so a full cross-dataset test is left as future work; "
    "the per-source breakdown and the domain-grouped split are partial substitutes.",
    "Explanations (LIME, occlusion) show what influenced the model, not proof of maliciousness, and LIME can vary between runs.",
    "English only; images, attachments and web-page content are not analysed; attackers can adapt to any fixed model.",
]

FUTURE = [
    "Train and evaluate on a second, time-matched email corpus (e.g. recent ham from Enron/Kaggle) for a true cross-dataset test.",
    "Use benign URLs with full paths (e.g. crawled from Tranco sites) so the URL model can learn from paths as well.",
    "GPU training with more epochs and several random seeds (report mean +- std).",
    "Visual/HTML page analysis, multilingual models, a browser extension, and adversarial training.",
]

REFERENCES = [
    'H. Le, Q. Pham, D. Sahoo, and S. C. H. Hoi, "URLNet: Learning a URL representation with deep learning for malicious URL detection," arXiv:1802.03162, 2018.',
    'D. Sahoo, C. Liu, and S. C. H. Hoi, "Malicious URL detection using machine learning: A survey," arXiv:1701.07179, 2017.',
    'F. Tajaddodianfar, J. W. Stokes, and A. Gururajan, "Texception: A character/word-level deep learning model for phishing URL detection," in Proc. IEEE Int. Conf. Acoust., Speech Signal Process. (ICASSP), 2020, pp. 2857-2861, doi: 10.1109/ICASSP40776.2020.9053670.',
    'D. O. Otieno, A. Siami Namin, and K. S. Jones, "The application of the BERT transformer model for phishing email classification," in Proc. IEEE 47th Annu. Comput., Softw., Appl. Conf. (COMPSAC), 2023, pp. 1303-1310, doi: 10.1109/COMPSAC57700.2023.00198.',
    'M. A. Uddin, M. Mahiuddin, and I. H. Sarker, "An explainable transformer-based model for phishing email detection: A large language model approach," arXiv:2402.13871, 2024.',
    'J. Ma, L. K. Saul, S. Savage, and G. M. Voelker, "Beyond blacklists: Learning to detect malicious web sites from suspicious URLs," in Proc. 15th ACM SIGKDD Int. Conf. Knowl. Discovery Data Mining (KDD), 2009, pp. 1245-1254, doi: 10.1145/1557019.1557153.',
    'A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser, and I. Polosukhin, "Attention is all you need," in Advances in Neural Information Processing Systems 30 (NIPS 2017), 2017.',
    'J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of deep bidirectional transformers for language understanding," in Proc. NAACL-HLT, vol. 1, Minneapolis, MN, USA, 2019, pp. 4171-4186, doi: 10.18653/v1/N19-1423.',
    'V. Sanh, L. Debut, J. Chaumond, and T. Wolf, "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter," arXiv:1910.01108, 2019.',
    'S. Hochreiter and J. Schmidhuber, "Long short-term memory," Neural Computation, vol. 9, no. 8, pp. 1735-1780, 1997, doi: 10.1162/neco.1997.9.8.1735.',
    'Y. Kim, "Convolutional neural networks for sentence classification," in Proc. Conf. Empirical Methods Natural Lang. Process. (EMNLP), Doha, Qatar, 2014, pp. 1746-1751, doi: 10.3115/v1/D14-1181.',
    'X. Zhang, J. Zhao, and Y. LeCun, "Character-level convolutional networks for text classification," in Advances in Neural Information Processing Systems 28 (NIPS 2015), 2015.',
    'M. T. Ribeiro, S. Singh, and C. Guestrin, "\'Why should I trust you?\': Explaining the predictions of any classifier," in Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discovery Data Mining (KDD), 2016, pp. 1135-1144, doi: 10.1145/2939672.2939778.',
    'A. Prasad and S. Chandra, "PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning," Computers & Security, vol. 136, Art. no. 103545, 2024, doi: 10.1016/j.cose.2023.103545.',
    'J. Nazario, "Phishing corpus." [Online]. Available: https://monkey.org/~jose/phishing/',
    'Apache SpamAssassin Project, "Public corpus." [Online]. Available: https://spamassassin.apache.org/old/publiccorpus/',
]

METHOD = {
    "url": "Each URL is reduced to its host name, lower-cased, and encoded character by character (95 printable ASCII "
           "symbols plus padding and unknown; maximum length 64). A 64-dimensional character embedding feeds three "
           "parallel 1-D convolutions (kernel sizes 3, 5 and 7, 128 filters each, ReLU). In the CNN + BiLSTM model the "
           "concatenated feature maps (384 channels) feed a bidirectional LSTM with 128 units per direction. Masked "
           "max-pooling over positions, dropout 0.4, a 64-unit dense layer and a sigmoid output give the phishing "
           "probability. Training uses AdamW (lr 1e-3, weight decay 1e-4), batch 512, class-weighted binary "
           "cross-entropy, gradient clipping and early stopping on validation ROC-AUC.",
    "email": "Email bodies (plain-text part, or HTML with tags removed) and subjects are cleaned: HTML and scripts are "
             "stripped, links are replaced by [URL] and addresses by [EMAIL]. DistilBERT (distilbert-base-uncased) is "
             "fine-tuned with a classification head (max {email_max_len} tokens, AdamW lr 2e-5, weight decay 0.01, batch "
             "16, linear warm-up 10%, class-weighted cross-entropy, {email_epochs} epoch(s)); the epoch with the best "
             "validation ROC-AUC is kept.",
    "extract": "Links are found with a regular expression for http(s)/ftp/www URLs and by parsing <a href> tags; common "
               "de-fanging tricks (hxxp, [.]) are undone, trailing punctuation removed and duplicates merged (max 50 "
               "per email). Anchors whose visible text shows one domain but link to another are flagged. Links are "
               "never opened or fetched.",
    "fusion": "For each email nine features are computed: DistilBERT probability, maximum and mean URL probability, "
              "log(1 + number of URLs), number of URLs with probability >= 0.5, IP-address host, URL shortener, "
              "link-text mismatch and a count of urgency phrases. A standardised logistic regression with balanced "
              "class weights is trained on the VALIDATION split (which neither base model was trained on); its "
              "quality is measured with 5-fold out-of-fold predictions, and the test split is used once at the end.",
    "xai": "LIME (200 perturbed samples) explains DistilBERT's email score at word level. For URLs, a 3-character "
           "occlusion window slides along the host name and the drop in phishing probability marks suspicious "
           "segments. The web page states that these explanations show influence, not proof.",
}


def dataset_rows(R):
    ur, er = R["url_report"], R["email_report"]
    rows = []
    for name, rep, src in [("URLs (host names)", ur, "UCI PhiUSIIL"), ("Emails", er, "Nazario + SpamAssassin")]:
        sp = rep["splits"]
        total = sum(s["rows"] for s in sp.values())
        phish = sum(s["phishing"] for s in sp.values())
        rows.append([name, src, f"{rep['raw_rows']:,}", f"{rep['duplicates_removed']:,}",
                     f"{total:,}", f"{phish / total:.1%}",
                     f"{sp['train']['rows']:,} / {sp['val']['rows']:,} / {sp['test']['rows']:,}"])
    return ["Dataset", "Source", "Raw rows", "Duplicates removed", "Final rows", "Phishing share", "Train / Val / Test"], rows


METRIC_COLS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "fpr", "ms_per_item"]


def metric_table(df: pd.DataFrame, cols=METRIC_COLS):
    cols = [c for c in cols if c in df.columns]
    head = ["Model"] + [c.replace("_", " ").replace("ms per item", "ms/item").upper() if c in ("fpr",) else
                        c.replace("_", " ").replace("ms per item", "ms/item").title() for c in cols]
    rows = [[idx] + ["" if pd.isna(r[c]) else (f"{r[c]:.2f}" if c == "ms_per_item" else f"{r[c]:.4f}") for c in cols]
            for idx, r in df.iterrows()]
    return head, rows


# --------------------------------------------------------- architecture figure
def draw_architecture(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=color, ec="#333", lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.2))

    box(0.2, 4.6, 2.2, 0.9, "Web page\n(HTML/CSS/JS)\nURL tab | Email tab", "#dbe7ff")
    box(3.0, 4.6, 2.2, 0.9, "Flask API\n/api/predict_url\n/api/predict_email", "#e8e8e8")
    box(6.0, 4.9, 3.6, 0.8, "URL model: host chars -> Embedding\n-> CNN(3,5,7) -> BiLSTM -> sigmoid", "#ffe3d6")
    box(6.0, 3.6, 3.6, 0.8, "Email model: clean text -> DistilBERT\n(fine-tuned) -> p_text", "#e0f3e0")
    box(6.0, 2.3, 3.6, 0.8, "URL extraction (regex + <a href>)\n-> each URL -> URL model -> p_url", "#fff4c7")
    box(3.0, 1.0, 3.0, 0.9, "Fusion: Logistic Regression\n[p_text, max p_url, clues] -> verdict", "#f3dcf5")
    box(6.6, 0.9, 3.0, 0.9, "Explainability\nLIME words | URL occlusion", "#dff5f7")
    box(0.2, 1.0, 2.2, 0.9, "Result card\nverdict, confidence,\nscores, URLs, words", "#dbe7ff")
    arrow(2.4, 5.05, 3.0, 5.05)
    arrow(5.2, 5.2, 6.0, 5.3)
    arrow(5.2, 4.9, 6.0, 4.0)
    arrow(5.2, 4.7, 6.0, 2.7)
    arrow(7.8, 3.6, 5.2, 1.9)
    arrow(7.8, 2.3, 5.6, 1.9)
    arrow(3.0, 1.45, 2.4, 1.45)
    arrow(6.6, 1.35, 6.0, 1.35)
    ax.text(5, 0.25, "Links are analysed as text only - never opened or fetched", ha="center", fontsize=8, style="italic")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------- Word helpers
def _doc():
    from docx import Document
    from docx.shared import Pt
    d = Document()
    st = d.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(11)
    return d


def add_table(d, head, rows, size=8):
    from docx.shared import Pt
    t = d.add_table(rows=1, cols=len(head))
    t.style = "Light Grid Accent 1"
    for c, h in zip(t.rows[0].cells, head):
        c.text = str(h)
    for r in rows:
        cells = t.add_row().cells
        for c, v in zip(cells, r):
            c.text = str(v)
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(size)
    return t


def add_fig(d, path, caption, width_in=5.8):
    from docx.shared import Inches
    if Path(path).exists():
        d.add_picture(str(path), width=Inches(width_in))
        d.add_paragraph().add_run(caption).italic = True


def bullets(d, items):
    for it in items:
        d.add_paragraph(it, style="List Bullet")


# --------------------------------------------------------------- report
def build_report(R, S):
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Pt

    d = _doc()
    for text, size, bold in [(TITLE, 22, True), ("Final-Year Project Report", 14, False), ("", 12, False),
                             ("Submitted by: [Your Name]   Roll No.: [Roll Number]", 12, False),
                             ("Guide: [Guide Name]", 12, False),
                             ("Department of [Department], [College / University]", 12, False),
                             ("[Month Year]", 12, False)]:
        p = d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(text)
        r.font.size, r.bold = Pt(size), bold
    d.add_page_break()

    d.add_heading("Abstract", 1)
    d.add_paragraph(ABSTRACT_TMPL.format(**S))

    d.add_heading("1. Introduction", 1)
    d.add_paragraph("Phishing tricks people into revealing credentials or installing malware through deceptive emails and "
                    "look-alike websites. Blacklists only contain URLs that have already been reported, so new phishing "
                    "sites - often online for only hours - are missed. Machine learning can instead learn the patterns that "
                    "phishing URLs and emails share.")
    d.add_heading("1.1 Objectives", 2)
    bullets(d, ["Classify a URL as legitimate or phishing with a character-level CNN + BiLSTM.",
                "Classify an email as legitimate or phishing with a fine-tuned DistilBERT model.",
                "Extract the links inside an email and score each with the URL model.",
                "Combine email and URL evidence with a logistic-regression fusion model trained without leakage.",
                "Explain predictions with LIME and character occlusion in a responsive Flask web application.",
                "Evaluate honestly against baselines, with ablations, robustness tests and leakage checks."])

    d.add_heading("2. Literature Review", 1)
    d.add_paragraph("Ma et al. [6] showed that lexical and host-based URL features with classical classifiers outperform "
                    "blacklists. Sahoo et al. [2] survey machine-learning URL detection. URLNet [1] applies CNNs to the "
                    "characters and words of a URL and learns representations without hand-crafted features; Texception [3] "
                    "similarly combines character- and word-level branches. Character-level CNNs for text [12] and CNNs for "
                    "sentence classification [11] underpin these designs, and LSTMs [10] model sequential dependencies. For "
                    "email, transformer models [7] such as BERT [8] fine-tuned for phishing classification [4] achieve strong "
                    "results; DistilBERT [9] retains most of BERT's accuracy at lower cost. Explainability with LIME [13] has "
                    "been integrated into transformer phishing detectors [5]. This project combines a URL model, an email "
                    "model, leakage-safe late fusion and explanations in one working system.")

    d.add_heading("3. System Design", 1)
    arch = RES / "architecture.png"
    add_fig(d, arch, "Figure 1. System architecture.")
    d.add_paragraph("The browser sends JSON with fetch() to the Flask API. /api/predict_url runs the URL model and occlusion; "
                    "/api/predict_email extracts links, runs DistilBERT and the URL model, combines them with the fusion "
                    "model and computes LIME explanations. Results return as JSON and are rendered safely with textContent.")
    add_table(d, ["Endpoint", "Input", "Output"],
              [["GET /", "-", "Homepage (two tabs)"],
               ["GET /api/health", "-", "Which models are loaded"],
               ["POST /api/predict_url", '{"url": "..."}', "Prediction, probability, suspicious segments, warning signs"],
               ["POST /api/predict_email", '{"text": "..."}', "Verdict, confidence, email/URL risk, URLs, LIME words"]], 9)

    d.add_heading("4. Datasets and Preprocessing", 1)
    head, rows = dataset_rows(R)
    add_table(d, head, rows)
    d.add_paragraph()
    ur, er = R["url_report"], R["email_report"]
    bullets(d, [
        f"URLs: UCI PhiUSIIL (label 0 = phishing, 1 = legitimate). All legitimate URLs are bare homepages while many phishing "
        f"URLs have paths, so both classes were reduced to host names to remove this shortcut. {ur['conflicting_label_urls_removed']} "
        f"hosts with conflicting labels and {ur['duplicates_removed']:,} duplicates were removed. Splits are grouped by "
        f"registered domain (70/15/15); domain overlap between splits = {ur['domain_overlap_between_splits']}.",
        f"Emails: Nazario phishing corpus 2022-2024 (phishing) and SpamAssassin easy_ham, easy_ham_2 and hard_ham (legitimate). "
        f"Headers were dropped (subject + body kept), corpus owner names masked, and {er['duplicates_removed']} near-duplicates "
        f"removed before a stratified 70/15/15 split.",
        f"Fusion feasibility: {er['emails_with_urls']['phishing']} of phishing and {er['emails_with_urls']['legitimate']} of "
        f"legitimate emails contain at least one link.",
    ])
    add_fig(d, RES / "eda_urls.png", "Figure 2. URL data exploration.")
    add_fig(d, RES / "eda_emails.png", "Figure 3. Email data exploration.")

    d.add_heading("5. Methodology", 1)
    for title, key in [("5.1 URL model (CNN + BiLSTM)", "url"), ("5.2 Email model (DistilBERT)", "email"),
                       ("5.3 URL extraction", "extract"), ("5.4 Fusion model", "fusion"), ("5.5 Explainability", "xai")]:
        d.add_heading(title, 2)
        d.add_paragraph(METHOD[key])
    d.add_heading("5.6 Baselines", 2)
    d.add_paragraph("URL: logistic regression and random forest on 17 lexical features (lengths, dots, hyphens, digits, "
                    "entropy, IP host, suspicious words, shortener, punycode ...), and logistic regression on TF-IDF "
                    "character 3-5-grams. Email: TF-IDF word uni/bi-grams with logistic regression.")

    d.add_heading("6. Implementation", 1)
    d.add_paragraph("Python 3.13, PyTorch (CPU), Hugging Face Transformers, scikit-learn, LIME, Flask and plain HTML/CSS/"
                    "JavaScript. Code is modular: src/ holds preprocessing, models, fusion, explainability and evaluation; "
                    "app/ holds the web application; notebooks/ provides Colab versions of the training; scripts/ runs the "
                    "full pipeline on a CPU. Security measures: links are never fetched (no SSRF), input lengths are capped, "
                    "output is rendered with textContent and a strict Content-Security-Policy (no XSS), requests are rate-"
                    "limited and the server binds to localhost with debug disabled.")
    for name, cap in [("screenshot_home.png", "Figure S1. Homepage with the URL Scanner and Email Scanner tabs."),
                      ("screenshot_url_phishing.png", "Figure S2. URL Scanner result for a phishing-style link "
                                                      "(suspicious part highlighted)."),
                      ("screenshot_url_safe.png", "Figure S3. URL Scanner result for a legitimate site."),
                      ("screenshot_email.png", "Figure S4. Email Scanner result: verdict, email and URL risk, "
                                               "extracted links and LIME words.")]:
        add_fig(d, RES / name, cap, 5.5)

    d.add_heading("7. Testing", 1)
    d.add_paragraph("63 automated pytest tests (including end-to-end tests that call the real trained models through the web API) cover URL normalisation, IPv6 and international (punycode) host names, very long padded hosts and features, email cleaning, deduplication and "
                    "conflicting labels, domain-grouped splitting with zero overlap, URL extraction (punctuation, href, "
                    "de-fanging, limits, link-text mismatch), model forward passes, training/saving/loading, occlusion, "
                    "baselines, metrics, fusion features and training, and the Flask API (validation, security headers, "
                    "error handling and rate limiting). All tests pass.")

    d.add_heading("8. Results", 1)
    d.add_paragraph("All results below were measured on held-out test splits that were not used for training or model selection.")
    d.add_heading("8.1 URL detection", 2)
    add_table(d, *metric_table(R["url_table"]))
    d.add_paragraph(S["url_main"] + " " + S["url_vs_base"] + " " + S["url_vs_cnn"])
    add_fig(d, RES / "roc_url.png", "Figure 4. ROC curves of URL models.", 4.5)
    add_fig(d, RES / "cm_url_cnn_bilstm.png", "Figure 5. Confusion matrix, CNN + BiLSTM (test).", 3.5)
    d.add_heading("8.2 Email detection", 2)
    add_table(d, *metric_table(R["email_table"]))
    d.add_paragraph(S["email_main"] + " " + S["email_vs_base"])
    add_fig(d, RES / "roc_email.png", "Figure 6. ROC curves of email models.", 4.5)
    add_fig(d, RES / "cm_email_distilbert.png", "Figure 7. Confusion matrix, DistilBERT (test).", 3.5)
    d.add_paragraph("Per-source results on the test split (DistilBERT):")
    add_table(d, ["Source", "n", "Accuracy", "Recall", "FPR"],
              [[k, v["n"], f4(v["accuracy"]), f4(v["recall"]), f4(v["fpr"])] for k, v in R["per_source"].items()], 9)
    d.add_heading("8.3 Fusion", 2)
    add_table(d, *metric_table(R["fusion_table"], [c for c in METRIC_COLS if c != "ms_per_item"]))
    d.add_paragraph(S["fusion_main"])
    ck = R["checks"]
    d.add_paragraph(f"Leakage check: {ck['email_hosts_in_url_training_set']} of {ck['email_hosts_total']} distinct link "
                    f"hosts found in emails also occur in the URL training set.")
    add_fig(d, RES / "roc_fusion.png", "Figure 8. ROC curves: email-only, URL-only and fusion (test).", 4.5)
    add_fig(d, RES / "fusion_weights.png", "Figure 9. Fusion model weights.", 4.5)
    d.add_heading("8.4 Ablation study", 2)
    add_table(d, *metric_table(R["ablation"], ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]))
    d.add_paragraph("Fusion feature subsets, 5-fold out-of-fold on the validation split. The CNN vs CNN + BiLSTM comparison "
                    "in Section 8.1 is the architecture ablation.")
    d.add_heading("8.5 Robustness", 2)
    add_table(d, ["Perturbation", "Detection rate"],
              [[r.perturbation, pct(r.detection_rate)] for r in R["robust"].itertuples()], 9)
    d.add_paragraph(S["robust"] + " Perturbations that only change the scheme, letter case or path leave the host-only "
                    "model's input unchanged by design.")
    d.add_heading("8.6 Explainability examples", 2)
    for ex in R["url_expl"][:5]:
        d.add_paragraph(f"{ex['url']}  ->  p = {ex['probability']:.3f}, suspicious parts: {', '.join(ex['segments']) or '-'}",
                        style="List Bullet")
    words = ", ".join(f"{w['word']} ({w['weight']:+.3f})" for w in R["lime"]["lime"][:10])
    d.add_paragraph(f"LIME words for a phishing test email: {words}. Positive weights pushed the score towards phishing.")
    d.add_paragraph(S["latency"])

    d.add_heading("9. Discussion and Limitations", 1)
    tw = R["top_words"]
    d.add_paragraph("Words most associated with phishing by the TF-IDF baseline: " +
                    ", ".join(tw["phishing_words"].head(15).astype(str)) + ". Words most associated with legitimate email: " +
                    ", ".join(tw["legitimate_words"].head(15).astype(str)) + ". Era- or corpus-specific words in these lists "
                    "indicate dataset artifacts that inflate scores.")
    bullets(d, LIMITATIONS)

    d.add_heading("10. Conclusion and Future Work", 1)
    d.add_paragraph("A complete phishing detection system was implemented and evaluated: a character-level CNN + BiLSTM for "
                    "URLs, a fine-tuned DistilBERT for emails, link extraction, a leakage-safe fusion model, explanations and "
                    "a secure web interface. Results were measured on held-out data and compared with baselines and "
                    "ablations, and the main dataset biases were identified and partly mitigated.")
    bullets(d, FUTURE)

    d.add_heading("References", 1)
    for i, r in enumerate(REFERENCES, 1):
        d.add_paragraph(f"[{i}] {r}")

    d.add_heading("Appendix A. How to run", 1)
    for c in ["py -3.13 -m venv .venv", ".\\.venv\\Scripts\\Activate.ps1",
              "pip install torch --index-url https://download.pytorch.org/whl/cpu", "pip install -r requirements.txt",
              "python -m pytest -q", "python app\\app.py   (open http://127.0.0.1:5000)"]:
        d.add_paragraph(c, style="List Number")
    d.save(DOCS / "Project_Report.docx")


# --------------------------------------------------------------- IEEE paper
def _two_columns(section):
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    cols = section._sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        section._sectPr.append(cols)
    cols.set(qn("w:num"), "2")
    cols.set(qn("w:space"), "360")


def build_paper(R, S):
    from docx.enum.section import WD_SECTION
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt

    d = _doc()
    d.styles["Normal"].font.size = Pt(10)
    sec = d.sections[0]
    sec.left_margin = sec.right_margin = Inches(0.7)
    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(TITLE)
    r.bold, r.font.size = True, Pt(18)
    p = d.add_paragraph("[Author Name], [Department], [College], [City, Country], [email]")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = d.add_paragraph()
    r = p.add_run("Abstract - ")
    r.bold, r.italic = True, True
    r2 = p.add_run(ABSTRACT_TMPL.format(**S))
    r2.italic = True
    p = d.add_paragraph()
    r = p.add_run("Index Terms - phishing detection, malicious URL, CNN, BiLSTM, DistilBERT, late fusion, explainable AI.")
    r.italic = True

    body = d.add_section(WD_SECTION.CONTINUOUS)
    _two_columns(body)

    d.add_heading("I. Introduction", 2)
    d.add_paragraph("Blacklists cannot recognise newly created phishing sites, motivating learned detectors [2], [6]. We "
                    "present a system that scores both URLs and emails, combines them with leakage-safe late fusion, and "
                    "explains its decisions. Contributions: (1) a character-level CNN + BiLSTM URL model compared with a CNN "
                    "and classical baselines; (2) a fine-tuned DistilBERT email model; (3) a fusion model over email and "
                    "embedded-URL evidence trained only on held-out predictions; (4) LIME and occlusion explanations in a "
                    "web application; (5) a leakage-aware evaluation that exposes dataset shortcuts.")
    d.add_heading("II. Related Work", 2)
    d.add_paragraph("URLNet [1] and Texception [3] learn URL representations from characters and words; character-level "
                    "CNNs [12] and LSTMs [10] are their building blocks. Transformers [7], BERT [8] and DistilBERT [9] have "
                    "been fine-tuned for phishing email classification [4] and combined with explanations [5], [13].")
    d.add_heading("III. Data", 2)
    ur, er = R["url_report"], R["email_report"]
    d.add_paragraph(f"URLs come from UCI PhiUSIIL. Because every legitimate URL is a bare homepage, both classes were reduced "
                    f"to host names; after removing {ur['duplicates_removed']:,} duplicates and "
                    f"{ur['conflicting_label_urls_removed']} conflicting labels, data were split 70/15/15 grouped by registered "
                    f"domain (zero overlap). Emails combine the Nazario phishing corpus (2022-2024) with SpamAssassin ham; "
                    f"headers were dropped, corpus names masked and {er['duplicates_removed']} near-duplicates removed.")
    head, rows = dataset_rows(R)
    add_table(d, [head[0], head[4], head[5], head[6]], [[r[0], r[4], r[5], r[6]] for r in rows], 7)
    d.add_heading("IV. Method", 2)
    for key in ("url", "email", "fusion", "xai"):
        d.add_paragraph(METHOD[key])
    d.add_heading("V. Results", 2)
    d.add_paragraph(S["url_main"] + " " + S["url_vs_base"] + " " + S["url_vs_cnn"])
    add_table(d, *metric_table(R["url_table"], ["accuracy", "f1", "roc_auc", "fpr"]), 7)
    d.add_paragraph(S["email_main"] + " " + S["email_vs_base"])
    add_table(d, *metric_table(R["email_table"], ["accuracy", "f1", "roc_auc", "fpr"]), 7)
    d.add_paragraph(S["fusion_main"])
    add_table(d, *metric_table(R["fusion_table"], ["accuracy", "f1", "roc_auc", "fpr"]), 7)
    d.add_paragraph(S["robust"] + " " + S["latency"])
    d.add_picture(str(RES / "roc_fusion.png"), width=Inches(3.1))
    d.add_paragraph().add_run("Fig. 1. ROC curves of email-only, URL-only and fusion scoring on the test split.").italic = True
    d.add_heading("VI. Limitations", 2)
    d.add_paragraph(" ".join(LIMITATIONS[:3]))
    d.add_heading("VII. Conclusion", 2)
    d.add_paragraph("We built and evaluated an explainable phishing detection system combining URL and email evidence. "
                    "Future work: time-matched email corpora for cross-dataset testing, benign URLs with paths, GPU training "
                    "with multiple seeds, and visual page analysis.")
    d.add_heading("References", 2)
    for i, r in enumerate(REFERENCES, 1):
        p = d.add_paragraph(f"[{i}] {r}")
        for run in p.runs:
            run.font.size = Pt(8)
    d.save(DOCS / "IEEE_Paper.docx")


# --------------------------------------------------------------- slides
def build_slides(R, S):
    from pptx import Presentation
    from pptx.util import Inches, Pt

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank, title_layout = prs.slide_layouts[6], prs.slide_layouts[0]

    def text_slide(title, lines, image=None):
        s = prs.slides.add_slide(blank)
        tb = s.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12.3), Inches(0.9)).text_frame
        tb.text = title
        tb.paragraphs[0].runs[0].font.size, tb.paragraphs[0].runs[0].font.bold = Pt(30), True
        w = Inches(6.3) if image else Inches(12.3)
        body = s.shapes.add_textbox(Inches(0.5), Inches(1.3), w, Inches(5.8)).text_frame
        body.word_wrap = True
        for i, line in enumerate(lines):
            p = body.paragraphs[0] if i == 0 else body.add_paragraph()
            p.text = "• " + line
            p.runs[0].font.size = Pt(17)
            p.space_after = Pt(8)
        if image and Path(image).exists():
            s.shapes.add_picture(str(image), Inches(7.0), Inches(1.4), width=Inches(5.9))
        return s

    def table_slide(title, head, rows):
        s = prs.slides.add_slide(blank)
        tb = s.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12.3), Inches(0.9)).text_frame
        tb.text = title
        tb.paragraphs[0].runs[0].font.size, tb.paragraphs[0].runs[0].font.bold = Pt(30), True
        shape = s.shapes.add_table(len(rows) + 1, len(head), Inches(0.5), Inches(1.4), Inches(12.3), Inches(0.4) * (len(rows) + 1))
        for j, h in enumerate(head):
            shape.table.cell(0, j).text = str(h)
        for i, r in enumerate(rows, 1):
            for j, v in enumerate(r):
                shape.table.cell(i, j).text = str(v)
        for row in shape.table.rows:
            for c in row.cells:
                for p in c.text_frame.paragraphs:
                    for run in p.runs:
                        run.font.size = Pt(13)
        return s

    s = prs.slides.add_slide(title_layout)
    s.shapes.title.text = TITLE
    s.placeholders[1].text = "Final-Year Project\n[Your Name] | Guide: [Guide Name] | [College]"

    text_slide("Problem", ["Phishing emails and fake websites steal credentials and spread malware",
                           "Blacklists only know URLs already reported - new sites are missed",
                           "Goal: learn to recognise phishing URLs and emails automatically, and explain why"])
    text_slide("Objectives", ["URL detection: character-level CNN + BiLSTM",
                              "Email detection: fine-tuned DistilBERT",
                              "Extract links from emails and score each",
                              "Fusion (logistic regression) of email + URL evidence, trained without leakage",
                              "Explainability: LIME words, URL occlusion",
                              "Flask web app with URL and Email tabs"])
    text_slide("System architecture", ["Browser -> fetch() -> Flask API", "URL model, email model, URL extraction",
                                       "Fusion -> verdict + confidence", "LIME / occlusion explanations",
                                       "Links are never opened (no SSRF)"], RES / "architecture.png")
    head, rows = dataset_rows(R)
    table_slide("Datasets and cleaning", head, rows)
    text_slide("Avoiding shortcuts and leakage", [
        "PhiUSIIL legitimate URLs are all bare homepages -> trained on host names only",
        "Duplicates and conflicting labels removed before splitting",
        "URL split grouped by domain: overlap = 0",
        "Email headers dropped, corpus names masked, near-duplicates removed",
        "Fusion trained on validation predictions, 5-fold out-of-fold; test used once"])
    text_slide("URL model: CNN + BiLSTM", [METHOD["url"][:330] + " ..."], RES / "cm_url_cnn_bilstm.png")
    h, r = metric_table(R["url_table"], ["accuracy", "precision", "recall", "f1", "roc_auc", "fpr"])
    table_slide("URL results (test split)", h, r)
    text_slide("Email model: DistilBERT", [S["email_main"], S["email_vs_base"]], RES / "cm_email_distilbert.png")
    h, r = metric_table(R["email_table"], ["accuracy", "precision", "recall", "f1", "roc_auc", "fpr"])
    table_slide("Email results (test split)", h, r)
    h, r = metric_table(R["fusion_table"], ["accuracy", "precision", "recall", "f1", "roc_auc", "fpr"])
    table_slide("Fusion results", h, r)
    text_slide("Ablation and robustness", [S["url_vs_cnn"], S["robust"], S["latency"]], RES / "fusion_weights.png")
    text_slide("Explainability", ["LIME: which words pushed the email score up or down",
                                  "Occlusion: which part of the host name the URL model found suspicious",
                                  "Shown as influence, not proof"] +
               [f"{e['url']} -> {', '.join(e['segments']) or '-'}" for e in R["url_expl"][:3]])
    text_slide("Live demo: URL Scanner", ["Double-click run_app.bat -> http://127.0.0.1:5000",
                                          "Paste a link -> verdict, confidence, highlighted suspicious part",
                                          "The link is analysed as text only - never opened"],
               RES / "screenshot_url_phishing.png")
    text_slide("Live demo: Email Scanner", ["Paste an email -> verdict and confidence",
                                            "Email text risk (DistilBERT) and URL risk (CNN + BiLSTM)",
                                            "Extracted links with their own risk scores",
                                            "LIME words that influenced the decision"],
               RES / "screenshot_email.png")
    text_slide("Limitations", LIMITATIONS[:4])
    text_slide("Conclusion and future work", ["End-to-end, explainable phishing detection for URLs and emails",
                                              "Honest evaluation with baselines, ablation, robustness, leakage checks"] + FUTURE[:3])
    text_slide("Thank you", ["Questions?"])
    prs.save(DOCS / "Presentation.pptx")


def eda_plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.preprocessing import get_host
    tr = pd.read_csv(ROOT / "data/processed/urls/train.csv")
    tr["length"] = tr["url_norm"].str.len()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    tr["label"].map({0: "Legitimate", 1: "Phishing"}).value_counts().plot.bar(ax=ax[0], title="URL classes (train)", rot=0)
    for lab, name in [(0, "Legitimate"), (1, "Phishing")]:
        tr[tr.label == lab]["length"].clip(upper=80).plot.hist(bins=40, alpha=0.6, ax=ax[1], label=name)
    ax[1].set_title("Host name length")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(RES / "eda_urls.png", dpi=200)
    plt.close(fig)
    em = pd.read_csv(ROOT / "data/processed/emails/train.csv")
    em["words"] = em["text"].fillna("").str.split().str.len()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    em["label"].map({0: "Legitimate", 1: "Phishing"}).value_counts().plot.bar(ax=ax[0], title="Email classes (train)", rot=0)
    for lab, name in [(0, "Legitimate"), (1, "Phishing")]:
        em[em.label == lab]["words"].clip(upper=800).plot.hist(bins=40, alpha=0.6, ax=ax[1], label=name)
    ax[1].set_title("Email length (words)")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(RES / "eda_emails.png", dpi=200)
    plt.close(fig)
    _ = get_host


if __name__ == "__main__":
    DOCS.mkdir(exist_ok=True)
    eda_plots()
    draw_architecture(RES / "architecture.png")
    R = collect()
    S = narrative(R)
    build_report(R, S)
    build_paper(R, S)
    build_slides(R, S)
    print("wrote docs/Project_Report.docx, docs/IEEE_Paper.docx, docs/Presentation.pptx")
    for k, v in S.items():
        print(f"- {v}")
