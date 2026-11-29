// Frontend logic (Phase 11).
// Simple idea: when you click Scan, this file sends your text to Flask with
// fetch(), waits for the JSON answer, and draws the result card.
// Safety: we only ever use textContent (never innerHTML) for data, so a
// malicious email cannot inject HTML or scripts into the page (prevents XSS).

const $ = (id) => document.getElementById(id);
let activeTab = "url";

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

const pct = (p) => `${(p * 100).toFixed(1)}%`;

function showStatus(message, isError) {
  const s = $("status");
  s.hidden = !message;
  s.textContent = message || "";
  s.classList.toggle("error", !!isError);
}

// ---------- tabs
document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    activeTab = tab.dataset.tab;
    document.querySelectorAll(".tab").forEach((t) => {
      const on = t === tab;
      t.classList.toggle("active", on);
      t.setAttribute("aria-selected", on);
    });
    $("panel-url").hidden = activeTab !== "url";
    $("panel-email").hidden = activeTab !== "email";
    cancelPending();
  });
});

$("email-input").addEventListener("input", (e) => { $("email-count").textContent = e.target.value.length; });
$("clear-btn").addEventListener("click", () => {
  $("url-input").value = ""; $("email-input").value = ""; $("email-count").textContent = "0";
  cancelPending();
});

// ---------- scan
// Every scan gets a number. Answers that arrive for an older scan (after a new scan, a tab
// switch or Clear) are ignored, so a late result can never appear in the wrong place.
let scanRun = 0;

function resetButton() {
  const btn = $("scan-btn");
  btn.disabled = false;
  btn.textContent = "Scan";
}

function cancelPending() {
  scanRun++;
  explainRun++;
  resetButton();
  $("results").hidden = true;
  showStatus("");
}

$("scan-btn").addEventListener("click", scan);
$("url-input").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); scan(); } });

async function scan() {
  const btn = $("scan-btn");
  if (btn.disabled) return; // a scan is already running (e.g. Enter pressed twice)
  const isUrl = activeTab === "url";
  const value = (isUrl ? $("url-input") : $("email-input")).value.trim();
  if (!value) { showStatus(isUrl ? "Please paste a URL." : "Please paste an email.", true); return; }

  const run = ++scanRun;
  explainRun++; // stop showing words from any earlier email
  btn.disabled = true;
  btn.textContent = "Scanning...";
  showStatus(isUrl ? "" : "Analysing the email...");
  try {
    const res = await fetch(isUrl ? "/api/predict_url" : "/api/predict_email?explain=0", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(isUrl ? { url: value } : { text: value }),
    });
    const data = await res.json().catch(() => ({ error: `Server error (${res.status})` }));
    if (run !== scanRun) return; // user moved on; ignore this old answer
    if (!res.ok) throw new Error(data.error || `Server error (${res.status})`);
    showStatus("");
    render(data);
    if (!isUrl) explainEmail(value);
  } catch (err) {
    if (run === scanRun) showStatus(err.message || "Could not reach the server.", true);
  } finally {
    if (run === scanRun) resetButton();
  }
}

// ---------- rendering
function scoreTile(label, value) {
  const box = el("div", "score");
  box.append(el("div", "k", label), el("div", "v", value));
  return box;
}

function riskPill(level, p) {
  return el("span", `pill ${level}`, `${level.toUpperCase()} ${pct(p)}`);
}

function highlightedUrl(text, segments) {
  // Builds <mark> spans for suspicious parts using text nodes only (safe).
  const wrap = el("div", "url-text");
  const segs = (segments || []).slice().sort((a, b) => a.start - b.start);
  let pos = 0;
  for (const s of segs) {
    if (s.start < pos) continue;
    wrap.append(document.createTextNode(text.slice(pos, s.start)));
    const m = el("mark", null, text.slice(s.start, s.end));
    m.title = `influence ${s.score}`;
    wrap.append(m);
    pos = s.end;
  }
  wrap.append(document.createTextNode(text.slice(pos)));
  return wrap;
}

function meter(p, cls) {
  const m = el("div", `meter ${cls || ""}`);
  const f = el("div", `meter-fill ${p >= 0.5 ? "bad" : "good"}`);
  f.style.width = pct(p);
  m.append(f);
  return m;
}

function setList(blockId, listId, items, makeItem) {
  const list = $(listId);
  list.replaceChildren();
  items.forEach((it) => list.append(makeItem(it)));
  $(blockId).hidden = items.length === 0;
}

function render(d) {
  const bad = d.prediction === "Phishing";
  const v = $("verdict");
  v.textContent = bad ? "⚠ PHISHING" : d.type === "url" ? "✓ LEGITIMATE" : "✓ SAFE";
  v.className = `badge ${bad ? "bad" : "good"}`;
  $("confidence").textContent = pct(d.confidence);
  const fill = $("meter-fill");
  fill.className = `meter-fill ${bad ? "bad" : "good"}`;
  fill.style.width = "0";
  requestAnimationFrame(() => { fill.style.width = pct(d.confidence); });

  const scores = $("scores");
  scores.replaceChildren(scoreTile("Phishing probability", pct(d.phishing_probability)));
  if (d.type === "email") {
    scores.append(
      scoreTile("Email text risk", pct(d.email_risk)),
      scoreTile("Highest URL risk", d.url_risk === null ? "no links" : pct(d.url_risk)),
      scoreTile("Links found", d.urls.length),
    );
  } else {
    scores.append(scoreTile("Risk level", d.risk_level.toUpperCase()));
  }

  // URL analysis
  const urlItems = d.type === "url"
    ? [{ url: d.url, normalized: d.normalized, phishing_probability: d.phishing_probability,
         risk_level: d.risk_level, segments: d.suspicious_segments }]
    : d.urls;
  setList("url-block", "url-list", urlItems, (u) => {
    const item = el("div", "url-item");
    const head = el("div", "url-head");
    const shown = u.normalized && u.segments && u.segments.length
      ? highlightedUrl(u.normalized, u.segments) : el("div", "url-text", u.url);
    head.append(shown, riskPill(u.risk_level, u.phishing_probability));
    item.append(head, meter(u.phishing_probability, "mini"));
    if (u.segments && u.segments.length) {
      item.append(el("p", "hint", `Suspicious parts: ${u.segments.map((s) => `"${s.text}"`).join(", ")}`));
    }
    return item;
  });

  setList("flags-block", "flags-list", d.lexical_flags || [], (f) => el("li", null, f));
  setList("mismatch-block", "mismatch-list", d.link_mismatches || [],
    (m) => el("li", null, `Shows "${m.shown}" but goes to "${m.actual}"`));

  renderWords(d.influential_words || []);

  $("note").textContent = d.note || "";
  $("method").textContent = d.method ? `Decision method: ${d.method}` : "";
  $("results").hidden = false;
  $("results").scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderWords(list, message) {
  const words = $("words");
  words.replaceChildren();
  if (message) words.append(el("span", "hint", message));
  list.forEach((w) => {
    const c = el("span", `chip ${w.weight > 0 ? "up" : "down"}`, w.word);
    c.title = `weight ${w.weight}`;
    words.append(c);
  });
  $("words-block").hidden = !message && list.length === 0;
}

let explainRun = 0;
async function explainEmail(text) {
  // The verdict is already on screen; LIME needs many model runs, so it comes a little later.
  const run = ++explainRun;
  renderWords([], "Working out which words influenced the decision (about 20-30 seconds)...");
  try {
    const res = await fetch("/api/explain_email", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const data = await res.json();
    if (run !== explainRun) return; // a newer scan started meanwhile
    if (!res.ok) throw new Error(data.error || "explanation failed");
    renderWords(data.influential_words || [], (data.influential_words || []).length ? null : "No words to explain.");
  } catch (err) {
    if (run === explainRun) renderWords([], `Could not compute the explanation: ${err.message}`);
  }
}

// ---------- optional link that pre-fills and scans: /#url=<encoded> or /#email=<encoded>
// (used for demo links and the report screenshots; nothing is sent anywhere except our own API)
function runFromHash() {
  const m = location.hash.match(/^#(url|email)=(.+)$/s);
  if (!m) return;
  let value;
  try {
    value = decodeURIComponent(m[2]);
  } catch {
    showStatus("This demo link is broken (it is not correctly encoded).", true);
    return;
  }
  document.getElementById(`tab-${m[1]}`).click();
  (m[1] === "url" ? $("url-input") : $("email-input")).value = value;
  $("email-count").textContent = $("email-input").value.length;
  scan();
}

// ---------- model status on load
fetch("/api/health")
  .then((r) => r.json())
  .then((h) => {
    if (!h.ready) showStatus(`Models not loaded: ${h.error}`, true);
    else if (!h.email_model) showStatus("Email model not trained yet. The URL Scanner works; the Email Scanner needs models/distilbert_email.");
    else if (!h.fusion_model) showStatus("Fusion model not trained yet. Email results use a simple fallback until models/fusion.joblib exists.");
    if (h.ready) runFromHash();
  })
  .catch(() => showStatus("Cannot reach the server.", true));
